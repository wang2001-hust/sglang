"""Convert a TeleChat4 MLA training YAML or an explicit Xing4 1T JSON into HF config.json.

Run with --yaml PATH --output-dir DIR. Only the model section is exported.
The default values follow the supplied training implementation. Use
--ffn-hidden-size and --scoring-func if the checkpoint differs from that code.
For the 4K Xing4 1T MLA export, use --xing4-1t PATH --output-dir DIR.
This offline tool never reads or rewrites model weights.
"""

import argparse
import json
import math
import warnings
from pathlib import Path


def _alias(model, name, alias, default=None):
    """Match ConfigConverter._apply_mapping_rule for duplicate aliases."""
    if name in model and alias in model and model[name] != model[alias]:
        raise ValueError(f"Conflicting model fields: {name}, {alias}")
    return model.get(name, model.get(alias, default))


def convert_model(model, *, ffn_hidden_size=None, scoring_func=None):
    """Return the HF model configuration without importing MindSpore or SGLang."""
    if not isinstance(model, dict) or model.get("model_type") != "telechat_v4":
        raise ValueError("Expected model.model_type: telechat_v4")
    if model.get("experimental_attention_variant") not in (
        None,
        "mla",
    ) or not model.get("multi_latent_attention", True):
        raise ValueError("Only TeleChat4 MLA training configurations are supported")
    if model.get("position_embedding_type", "yarn") != "yarn":
        raise ValueError("Expected YaRN position embeddings")

    required = (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "moe_intermediate_size",
        "n_routed_experts",
        "num_experts_per_tok",
    )
    config = {}
    for key in required:
        value = model.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Expected a positive integer for model.{key}")
        config[key] = value

    # TeleChatV4ConfigConverter does not map intermediate_size to ffn_hidden_size.
    # TransformerConfig.__post_init__ falls back to 4 * hidden_size for dense MLPs.
    width = model.get("ffn_hidden_size", 4 * model["hidden_size"])
    if ffn_hidden_size is not None:
        width = ffn_hidden_size
    elif model.get("intermediate_size", width) != width:
        warnings.warn(
            f"YAML intermediate_size={model['intermediate_size']} is not mapped by "
            f"the TeleChat4 training converter. Using ffn_hidden_size={width}. "
            "Check the dense FFN weights and override with --ffn-hidden-size if needed."
        )
    if type(width) is not int or width <= 0:
        raise ValueError("ffn_hidden_size must be a positive integer")

    # @ignore_and_delete_parameter removes scoring_func. The registered MF
    # default remains in force unless moe_router_score_function is supplied.
    if scoring_func is None:
        scoring_func = model.get("moe_router_score_function", "sqrtsoftplus")
        if model.get("scoring_func", scoring_func) != scoring_func:
            warnings.warn(
                f"MindFormers ignores scoring_func={model['scoring_func']}. Using "
                f"moe_router_score_function={scoring_func}. Verify the training "
                "configuration or set --scoring-func explicitly."
            )
    if scoring_func not in ("sqrtsoftplus", "sigmoid"):
        raise ValueError(f"Unsupported TeleChat4 router score: {scoring_func}")

    act = model.get("hidden_act", "silu")
    if act not in ("silu", "fusedswiglu", "situ") or not model.get(
        "gated_linear_unit", True
    ):
        raise ValueError("Expected gated silu, fusedswiglu or situ")
    if act == "situ":
        for name, default in (
            ("activation_situ_beta", 4.0),
            ("activation_situ_linear_beta", 25.0),
        ):
            value = model.get(name, default)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Expected a positive finite number for model.{name}")
            config[name] = float(value)
        fused = model.get("use_fused_situ_glu", False)
        if not isinstance(fused, bool):
            raise ValueError("Expected a boolean for model.use_fused_situ_glu")
        config["use_fused_situ_glu"] = fused
    clamp = _alias(model, "swiglu_limit", "activation_func_clamp_value", 10.0)
    hc = model.get("enable_hyper_connections", True)
    cmhc = model.get("enable_cmhc", False)
    hc_clamp = model.get("hc_sinkhorn_clamp")
    if cmhc and hc_clamp is not None:
        warnings.warn(
            "MindFormers rejects hc_sinkhorn_clamp with enable_cmhc. "
            "Keeping C-MHC and dropping hc_sinkhorn_clamp for inference."
        )
        hc_clamp = None
    if cmhc and model.get("mhc_megatron_compatibility", False):
        raise ValueError("C-MHC is incompatible with mhc_megatron_compatibility")

    # The router tests the absolute zero-based decoder index, including the
    # dense prefix. MTP is never a hash layer. A cutoff of 3 after two dense
    # blocks therefore enables hash routing on layer 2 only.
    dense = max(0, model.get("first_k_dense_replace") or 0)
    cutoff = _alias(model, "num_hash_layers", "moe_n_hash_layers", 3)
    if not (
        0 <= cutoff <= model["num_hidden_layers"]
        and dense <= model["num_hidden_layers"]
    ):
        raise ValueError("Invalid hash cutoff or dense prefix for this decoder depth")
    if model.get("moe_layer_freq", 1) != 1:
        raise ValueError(
            "Only contiguous MoE layers after a dense prefix are supported"
        )
    shared = model.get("n_shared_experts", 1)
    context = model.get("max_position_embeddings", model.get("seq_length", 4096))
    config.update(
        model_type="telechat_v4",
        architectures=["TeleChatV4ForCausalLM"],
        torch_dtype=model.get("params_dtype", "bfloat16"),
        bos_token_id=model.get("bos_token_id", 0),
        eos_token_id=model.get("eos_token_id", 1),
        pad_token_id=model.get("pad_token_id"),
        tie_word_embeddings=model.get("tie_word_embeddings", False),
        use_cache=True,
        rms_norm_eps=model.get("rms_norm_eps", 1e-6),
        initializer_range=model.get("initializer_range", 0.02),
        hidden_act="situ" if act == "situ" else "silu",
        telechat_hidden_act=act,
        swiglu_limit=clamp if act == "fusedswiglu" else None,
        intermediate_size=width,
        attention_bias=model.get("attention_bias", False),
        attention_dropout=model.get("attention_dropout", 0.0),
        num_key_value_heads=model.get(
            "num_key_value_heads", model["num_attention_heads"]
        ),
        head_dim=model["qk_nope_head_dim"] + model["qk_rope_head_dim"],
        max_position_embeddings=context,
        rope_theta=_alias(model, "rope_theta", "rotary_base", 10000.0),
        # MLA projections store adjacent RoPE pairs. MF deinterleaves both
        # Q and K before its NeoX rotation, preserving the attention scores.
        rope_interleave=True,
        rope_scaling=dict(
            rope_type="yarn",
            factor=model.get("rotary_scaling_factor", 40.0),
            original_max_position_embeddings=context,
            beta_fast=model.get("beta_fast", 32.0),
            beta_slow=model.get("beta_slow", 1.0),
            mscale=model.get("mscale", 0.707),
            mscale_all_dim=model.get("mscale_all_dim", 0.707),
        ),
        first_k_dense_replace=dense,
        moe_layer_freq=1,
        num_hash_layers=cutoff,
        n_shared_experts=shared,
        moe_shared_expert_intermediate_size=model.get(
            "moe_shared_expert_intermediate_size",
            shared * model["moe_intermediate_size"],
        ),
        routed_scaling_factor=_alias(
            model, "routed_scaling_factor", "moe_router_topk_scaling_factor", 2.5
        ),
        norm_topk_prob=model.get("norm_topk_prob", True),
        scoring_func=scoring_func,
        moe_router_enable_expert_bias=model.get("moe_router_enable_expert_bias", True),
        n_group=model.get("n_group") or 1,
        topk_group=model.get("topk_group") or 1,
        topk_method=model.get("topk_method", "noaux_tc"),
        enable_hyper_connections=hc,
        enable_hc_head=model.get("enable_hc_head", hc),
        hc_mult=_alias(model, "hc_mult", "num_residual_streams", 4),
        hc_sinkhorn_iters=_alias(
            model, "hc_sinkhorn_iters", "mhc_sinkhorn_iterations", 20
        ),
        hc_eps=_alias(model, "hc_eps", "mhc_layernorm_epsilon", 1e-6),
        mhc_megatron_compatibility=model.get("mhc_megatron_compatibility", False),
        use_fused_mhc=model.get("use_fused_mhc", False),
        use_fused_mhc_head=model.get("use_fused_mhc_head", False),
        enable_cmhc=cmhc,
        cmhc_gamma=model.get("cmhc_gamma", 1.0),
        cmhc_gamma_num_layers=model.get("cmhc_gamma_num_layers", 2),
        num_nextn_predict_layers=_alias(
            model, "num_nextn_predict_layers", "mtp_num_layers", 1
        ),
        mtp_share_parameters=model.get("mtp_share_parameters", True),
        mtp_enable_hyper_connections=model.get("mtp_enable_hyper_connections", hc),
    )
    if hc_clamp is not None:
        config["hc_sinkhorn_clamp"] = hc_clamp
    return config


def convert_xing4_1t(model):
    """Opt in to the specific 4K Xing4 MLA export labeled DeepseekV4.

    Never infer MLA from a generic DSV4 architecture name or rewrite a hybrid
    attention checkpoint. The training recipe supplies the missing HC head.
    """
    if not isinstance(model, dict):
        raise ValueError("Expected a Xing4 1T configuration object")
    expected = {
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "num_attention_heads": 128,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 384,
        "moe_intermediate_size": 2048,
        "num_experts_per_tok": 8,
        "hidden_act": "situ",
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "enable_cmhc": True,
        "hc_mult": 4,
        "max_position_embeddings": 4096,
        "rope_theta": 10000,
    }
    for key, value in expected.items():
        if model.get(key) != value:
            raise ValueError(f"Expected Xing4 1T {key}={value!r}")
    if any(model.get(k) for k in ("compress_ratios", "o_lora_rank", "index_topk")):
        raise ValueError("Xing4 1T MLA cannot use DeepSeek V4 hybrid attention")
    rope = model.get("rope_parameters")
    if (
        not isinstance(rope, dict)
        or rope.get("rope_type") != "default"
        or rope.get("rope_theta") != model["rope_theta"]
        or rope.get("factor", 1) != 1
        or rope.get("original_max_position_embeddings", 4096) != 4096
        or model.get("rope_scaling") is not None
    ):
        raise ValueError("Expected unscaled 4K default RoPE for Xing4 1T")
    if model.get("first_k_dense_replace", 0) or not model.get("enable_hc_head", True):
        raise ValueError("Expected all-MoE Xing4 1T with a learned HC head")
    if model.get("hc_sinkhorn_clamp") is not None:
        raise ValueError("Xing4 1T C-mHC cannot use hc_sinkhorn_clamp")
    mapped = dict(
        model,
        model_type="telechat_v4",
        params_dtype=model.get("torch_dtype", "bfloat16"),
        enable_hyper_connections=True,
        enable_hc_head=True,
        use_fused_mhc=model.get("use_fused_mhc", True),
        use_fused_mhc_head=model.get("use_fused_mhc_head", True),
        use_fused_situ_glu=model.get("use_fused_situ_glu", True),
    )
    cfg = convert_model(mapped, scoring_func=model["scoring_func"])
    # Xing4_0DecoderLayer passes rope_scaling=None to MLA for this rope type.
    cfg.pop("rope_scaling")
    cfg["rope_parameters"] = dict(rope)
    if "telechat_fp32_rope" in model:
        if not isinstance(model["telechat_fp32_rope"], bool):
            raise ValueError("telechat_fp32_rope must be a boolean")
        cfg["telechat_fp32_rope"] = model["telechat_fp32_rope"]
    cfg["experimental_attention_variant"] = "mla"
    return cfg


def _unique_fields(pairs):
    # The original export writes rope_theta twice (10000.0 and 10000).
    fields = {}
    for key, value in pairs:
        if key in fields and fields[key] != value:
            raise ValueError(f"Conflicting duplicate JSON field: {key}")
        fields[key] = value
    return fields


def convert_xing4_file(json_path, output_dir):
    model = json.loads(Path(json_path).read_bytes(), object_pairs_hook=_unique_fields)
    return _write_config(convert_xing4_1t(model), output_dir)


def convert_file(yaml_path, output_dir, **overrides):
    import yaml

    # Passing bytes lets PyYAML detect UTF-16 with BOM (the 7B configuration).
    try:
        document = yaml.safe_load(Path(yaml_path).read_bytes())
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid model YAML: {exc}") from exc
    if not isinstance(document, dict) or "model" not in document:
        raise ValueError("Expected a MindFormers YAML with a model: section")
    config = convert_model(document["model"], **overrides)
    return _write_config(config, output_dir)


def _write_config(config, output_dir):
    payload = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    target = Path(output_dir) / "config.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as out:
        out.write(payload)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--yaml", type=Path, help="MindFormers TeleChat4 model YAML")
    source.add_argument("--xing4-1t", type=Path, help="Xing4 1T 4K MLA JSON only")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--ffn-hidden-size", type=int, help="Dense FFN width from weights"
    )
    parser.add_argument("--scoring-func", choices=["sigmoid", "sqrtsoftplus"])
    args = parser.parse_args(argv)
    try:
        if args.xing4_1t is not None:
            if args.ffn_hidden_size is not None or args.scoring_func is not None:
                parser.error("Dense width and router overrides require --yaml")
            target = convert_xing4_file(args.xing4_1t, args.output_dir)
        else:
            target = convert_file(
                args.yaml,
                args.output_dir,
                ffn_hidden_size=args.ffn_hidden_size,
                scoring_func=args.scoring_func,
            )
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(target)


if __name__ == "__main__":
    main()
