"""Stream TeleChat-V4 MLA checkpoints into DeepseekV2WeightLoaderMixin.

Accept MindFormers' mixed HF export and *merged* MindFormers tensors.
The caller supplies complete tensors, including all experts of a native
weight1/weight2. Reassemble training-rank shards before calling this adapter.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

import torch

_Weight = tuple[str, torch.Tensor]

_TOP = {
    "embedding.word_embeddings.weight": "model.embed_tokens.weight",
    "embed.weight": "model.embed_tokens.weight",
    "embed_tokens.weight": "model.embed_tokens.weight",
    "output_layer.weight": "lm_head.weight",
    "head.weight": "lm_head.weight",
    "lm_head.weight": "lm_head.weight",
    "decoder.final_layernorm.weight": "model.norm.weight",
    "norm.weight": "model.norm.weight",
}
_ATTENTION = {
    "q_norm": "q_a_layernorm",
    "q_layernorm": "q_a_layernorm",
    "k_layernorm": "kv_a_layernorm",
    "kv_layernorm": "kv_a_layernorm",
    "linear_q_down_proj": "q_a_proj",
    "linear_kv_down_proj": "kv_a_proj_with_mqa",
    "linear_q_up_proj": "q_b_proj",
    "linear_kv_up_proj": "kv_b_proj",
    "linear_qb": "q_b_proj",
    "linear_kvb": "kv_b_proj",
    "linear_proj": "o_proj",
    "wo_b": "o_proj",
}
_MLP = {
    "gate.bias": "gate.e_score_correction_bias",
    "router.expert_bias": "gate.e_score_correction_bias",
    "expert_bias": "gate.e_score_correction_bias",
    "gate.tid2eid": "topk.tid2eid",
    "router.tid2eid": "topk.tid2eid",
    "router.weight": "gate.weight",
}
_PROJ = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
_TRAINING_STATE = re.compile(
    r"^(?:adam_\w+|exp_\w+|muon_\w+|main_param|momentum|optimizer)\."
    r"|^(?:epoch_num|global_step|step_num|loss_scale|global_batch_size)$"
    r"|\.(?:tokens_per_expert|global_tokens_per_expert|ga_steps|max_logits_val|"
    r"aux_loss|lm_loss|mtp_loss|indexer_loss|rotary_emb\.inv_freq)$"
)


def _split_experts(name, weight, config):
    """Convert MF [E,H,2F] or [E,F,H] to individual HF linear weights."""
    e, h, f = config.n_routed_experts, config.hidden_size, config.moe_intermediate_size
    gate_up = name.endswith("weight1")
    rows, cols = (h, 2 * f) if gate_up else (f, h)
    if weight.shape not in ((e, rows, cols), (e * rows, cols)):
        raise ValueError(
            f"{name}: expected merged [{e}, {rows}, {cols}] or "
            f"[{e * rows}, {cols}], got {tuple(weight.shape)}"
        )
    prefix = name.rsplit(".", 1)[0]
    for idx, expert in enumerate(weight.view(e, rows, cols)):
        if gate_up:
            # Routed experts always use contiguous gate|up, even for fusedswiglu.
            gate, up = expert.split(f, dim=1)
            yield f"{prefix}.{idx}.gate_proj.weight", gate.T.contiguous()
            yield f"{prefix}.{idx}.up_proj.weight", up.T.contiguous()
        else:
            yield f"{prefix}.{idx}.down_proj.weight", expert.T.contiguous()


def _attention(prefix, key, weight, config):
    # Ascend FIA cannot decode with the 7B latent dimension (256). Duplicate
    # the latent and RMS gain, preserving mean square and the RoPE tail, then
    # zero-extend B on its input axis: [B,0] @ [x,x] == B @ x. This works
    # both for the expanded prefill projections and for absorbed MLA decode.
    rank = getattr(config, "telechat_checkpoint_kv_rank", None)
    for name, tensor in _unpack_attention(prefix, key, weight, config):
        if rank is not None:
            if name.endswith(".kv_a_proj_with_mqa.weight"):
                latent, rope = tensor.split([rank, config.qk_rope_head_dim])
                tensor = torch.cat([latent, latent, rope])
            elif name.endswith(".kv_a_layernorm.weight"):
                tensor = torch.cat([tensor, tensor])
            elif name.endswith(".kv_b_proj.weight"):
                tensor = torch.cat([tensor, torch.zeros_like(tensor)], dim=1)
        yield name, tensor


def _unpack_attention(prefix, key, weight, config):
    proj, _, suffix = key.partition(".")
    q_rank = config.q_lora_rank
    if proj in ("linear_qkv", "fused_qkv_a_proj", "fused_qkv_a_proj_with_mqa"):
        # The mixin pairs q_a_proj and kv_a_proj_with_mqa by substring. Passing
        # the already-fused parameter name would look like an orphaned KV half.
        if suffix != "weight" or not weight.is_floating_point():
            raise ValueError(f"Unsupported packed/scaled fused MLA tensor: {key}")
        q_rows = q_rank or config.num_attention_heads * (
            config.qk_nope_head_dim + config.qk_rope_head_dim
        )
        rank = getattr(config, "telechat_checkpoint_kv_rank", config.kv_lora_rank)
        kv_rows = rank + config.qk_rope_head_dim
        if weight.shape != (q_rows + kv_rows, config.hidden_size):
            raise ValueError(
                f"{prefix}.{key}: expected [{q_rows + kv_rows}, "
                f"{config.hidden_size}], got {tuple(weight.shape)}"
            )
        q, kv = weight.split((q_rows, kv_rows))
        yield prefix + (".q_a_proj.weight" if q_rank else ".q_proj.weight"), q
        yield prefix + ".kv_a_proj_with_mqa.weight", kv
        return

    # A null attention variant exports the *low-rank* Q half as q_proj and
    # the ordinary output projection as wo_b. Real DSV4 hybrid is incompatible.
    if proj in (
        "wkv",
        "wo_a",
        "linear_kv_proj",
        "linear_o_group_proj",
        "compressor",
        "attn_sink",
    ):
        raise ValueError(f"Expected TeleChat MLA, got hybrid tensor {prefix}.{key}")
    if proj == "q_proj" and q_rank is not None:
        proj = "q_a_proj"
    yield f"{prefix}.{_ATTENTION.get(proj, proj)}.{suffix}", weight


def _mlp(prefix, key, weight, config):
    if key in ("experts.weight1", "experts.weight2"):
        yield from _split_experts(f"{prefix}.{key}", weight, config)
        return
    if key in ("linear_fc1.weight", "shared_experts.linear_fc1.weight"):
        if (
            weight.ndim != 2
            or weight.size(0) % 2
            or weight.size(1) != config.hidden_size
        ):
            raise ValueError(f"Invalid merged {prefix}.{key}: {tuple(weight.shape)}")
        hidden_act = getattr(config, "telechat_hidden_act", None) or config.hidden_act
        if hidden_act.lower() == "situ":
            gate, up = weight.chunk(2)
        else:
            gate, up = weight[::2], weight[1::2]
        stem = f"{prefix}." + key.removesuffix("linear_fc1.weight")
        yield stem + "gate_proj.weight", gate.contiguous()
        yield stem + "up_proj.weight", up.contiguous()
        return
    key = _MLP.get(key, key).replace("linear_fc2.", "down_proj.")
    key = re.sub(r"\bw[123]\b", lambda m: _PROJ[m[0]], key)
    if key == "topk.tid2eid" and weight.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{prefix}.{key}: expected integer expert IDs")
    yield f"{prefix}.{key}", weight


def _join(pending, name, part, weight, order, dim=0):
    pieces = pending.setdefault(name, {})
    if part in pieces:
        raise ValueError(f"Duplicate fragment {part} for {name}")
    pieces[part] = weight.clone()
    if len(pieces) == len(order):
        del pending[name]
        yield name, torch.cat([pieces[k] for k in order], dim=dim)


def _hc(prefix, key, weight, pending):
    if key == "rms_weight":
        # Native non-trainable RMS gain is fixed at one.
        if not torch.all(weight == 1):
            raise ValueError(f"{prefix}: non-unit HC RMS gain is unsupported")
        return
    split = re.fullmatch(r"(alpha|bias)_(pre|post|res)", key)
    if split:
        scale = split[1] == "alpha"
        if scale and weight.numel() != 1:
            raise ValueError(f"{prefix}.{key}: expected a scalar")
        name = prefix + (".hc_scale" if scale else ".hc_base")
        yield from _join(
            pending, name, split[2], weight.flatten(), ("pre", "post", "res")
        )
        return
    if key == "mapping_weight":
        weight = weight.T.contiguous()  # static graph [nH,D] -> [D,nH]
        key = "hc_fn"
    key = {"mapping_proj.weight": "hc_fn", "bias": "hc_base"}.get(key, key)
    yield f"{prefix}.{key}", weight


def iter_telechat_weights(
    weights: Iterable[_Weight], config, *, is_nextn: bool = False
) -> Iterator[_Weight]:
    """Yield the main network or the single NextN layer, in mixin naming.

    Assembles only split HC vectors and the optional draft E/H projection.
    HC tensors keep their original precision. The output names are suitable
    for do_load_weights(..., is_nextn=is_nextn).
    """
    pending = {}
    n_layers = config.num_hidden_layers
    draft_layer = 0 if n_layers == 1 else n_layers
    for raw, weight in weights:
        name = raw.removeprefix("model.")
        if _TRAINING_STATE.search(name):
            continue
        mtp = re.fullmatch(r"mtp\.(?:layers\.)?(\d+)\.(.+)", name)
        layer = re.fullmatch(r"(?:decoder\.)?layers\.(\d+)\.(.+)", name)
        if mtp:
            if not is_nextn:
                continue
            if int(mtp[1]) != 0:
                raise ValueError("Only one TeleChat NextN layer is supported")
            idx, key = draft_layer, mtp[2].removeprefix("transformer_layer.")
        elif layer:
            idx, key = int(layer[1]), layer[2]
            if (is_nextn and idx != draft_layer) or (not is_nextn and idx >= n_layers):
                continue
        elif is_nextn:
            continue
        else:
            if name.startswith(("hc_head_", "decoder.hc_head.", "hc_head.")):
                name = name.removeprefix("decoder.").replace("hc_head_", "hc_head.hc_")
                yield "model." + name.removesuffix(".weight"), weight
            else:
                yield _TOP.get(name, raw), weight
            continue

        prefix = f"model.layers.{idx}"
        if is_nextn:
            if key in ("norm.weight", "final_layernorm.weight"):
                key = "shared_head.norm.weight"
            elif key in ("e_proj.weight", "h_proj.weight"):
                yield from _join(
                    pending,
                    prefix + ".eh_proj.weight",
                    key[0],
                    weight,
                    ("e", "h"),
                    dim=1,
                )
                continue
            elif key.startswith(("hc_head_", "hc_head.")):
                key = key.replace("hc_head_", "hc_head.hc_").removesuffix(".weight")

        hc = re.fullmatch(r"hc_(attn|ffn)_(fn|base|scale)", key)
        if hc:
            key = f"{hc[1]}_hc.hc_{hc[2]}"
        module, _, leaf = key.partition(".")
        if module in ("attn_hc", "ffn_hc"):
            yield from _hc(f"{prefix}.{module}", leaf, weight, pending)
            continue
        if leaf.endswith(".scale"):
            leaf = leaf.removesuffix(".scale") + ".weight_scale_inv"
        if module in ("attn", "self_attention", "self_attn"):
            yield from _attention(prefix + ".self_attn", leaf, weight, config)
        elif module in ("ffn", "mlp"):
            yield from _mlp(prefix + ".mlp", leaf, weight, config)
        else:
            module = {
                "attn_norm": "input_layernorm",
                "ffn_norm": "post_attention_layernorm",
                "pre_mlp_layernorm": "post_attention_layernorm",
            }.get(module, module)
            yield f"{prefix}.{module}.{leaf}", weight

    if pending:
        raise ValueError(f"Incomplete TeleChat tensor fragments: {sorted(pending)}")


_HC_KEYS = (".hc_base", ".hc_fn", ".hc_scale")
_HASH_KEY = ".mlp.topk.tid2eid"
_BIAS_KEY = ".mlp.gate.e_score_correction_bias"


def _expert_keys(prefix, count, gate_up, shared=False):
    projections = ("gate_proj", "up_proj") if gate_up else ("down_proj",)
    for i in range(count + int(shared)):
        expert = f"experts.{i}" if i < count else "shared_experts"
        for proj in projections:
            yield f"{prefix}.{expert}.{proj}.weight"


def _required_keys(model, is_nextn):
    """Expand local, packed parameters to names *before* mixin fusion."""
    quantized = getattr(model, "quant_config", None) is not None
    n = model.config.num_hidden_layers
    for name, _ in model.named_parameters():
        if is_nextn:
            # NextN shares the target embedding and LM head.
            if name.startswith(("model.embed_tokens.", "lm_head.")):
                continue
            rest = name.removeprefix("model.").removeprefix("decoder.")
            name = f"model.layers.{0 if n == 1 else n}.{rest}"
        if name.endswith((*_HC_KEYS, _HASH_KEY)):
            yield name
        elif quantized:
            # Quant backends may replace or synthesize projections and scales.
            continue
        elif name.endswith(".fused_qkv_a_proj_with_mqa.weight"):
            prefix = name.rsplit(".", 2)[0]
            yield prefix + ".q_a_proj.weight"
            yield prefix + ".kv_a_proj_with_mqa.weight"
        elif name.endswith(".gate_up_proj.weight"):
            prefix = name.rsplit(".", 2)[0]
            yield prefix + ".gate_proj.weight"
            yield prefix + ".up_proj.weight"
        elif name.endswith((".experts.w13_weight", ".experts.w2_weight")):
            yield from _expert_keys(
                name.rsplit(".", 2)[0],
                model.config.n_routed_experts,
                name.endswith(".w13_weight"),
                bool(getattr(model, "num_fused_shared_experts", 0)),
            )
        elif name.endswith((".weight", _BIAS_KEY)):
            yield name


def _check_hash_ids(name, table, config):
    if table.ndim != 2 or not table.numel():
        raise ValueError(f"{name}: expected a non-empty token-to-expert matrix")
    expected = (
        getattr(config, "vocab_size", table.size(0)),
        getattr(config, "num_experts_per_tok", table.size(1)),
    )
    if table.shape != expected:
        raise ValueError(f"{name}: expected {expected}, got {tuple(table.shape)}")
    count = getattr(config, "n_routed_experts", None)
    if count is not None and (int(table.min()) < 0 or int(table.max()) >= count):
        raise ValueError(f"{name}: expert IDs must be in [0, {count})")


def iter_checked_telechat_weights(
    model, weights: Iterable[_Weight], *, is_nextn: bool = False
) -> Iterator[_Weight]:
    """Require full local coverage once. Online updates can provide a subset."""
    first_load = not getattr(model, "_telechat_loaded", False)
    required = set(_required_keys(model, is_nextn)) if first_load else set()
    config = model.config
    backbone = getattr(model, "model", None)
    start = getattr(backbone, "start_layer", 0)
    end = getattr(backbone, "end_layer", config.num_hidden_layers)
    strict = first_load and getattr(model, "quant_config", None) is None
    for name, tensor in iter_telechat_weights(weights, config, is_nextn=is_nextn):
        if not is_nextn and name.startswith("model.layers."):
            if not start <= int(name.split(".", 3)[2]) < end:
                continue
        if is_nextn and (
            name.endswith(_HASH_KEY)
            or (
                name.endswith(_HC_KEYS)
                and not getattr(config, "mtp_enable_hyper_connections", False)
            )
        ):
            raise ValueError(f"Incompatible TeleChat NextN weight: {name}")
        if name.endswith(_HASH_KEY):
            _check_hash_ids(name, tensor, config)
        if strict:
            # A hash layer has a table instead of a correction bias.
            if name.endswith((_HASH_KEY, _BIAS_KEY)) and name not in required:
                raise ValueError(f"Unexpected TeleChat routing weight: {name}")
            if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                # The mixin also accepts an entire [E, out, in] expert bank.
                count = config.n_routed_experts
                shared = getattr(model, "num_fused_shared_experts", 0)
                if tensor.ndim != 3 or tensor.size(0) not in (count, count + shared):
                    raise ValueError(f"{name}: expected {count} routed experts")
                required.difference_update(
                    _expert_keys(
                        name.rsplit(".", 2)[0],
                        count,
                        name.endswith(".gate_up_proj"),
                        tensor.size(0) > count,
                    )
                )
        required.discard(name)
        yield name, tensor
    if required:
        sample = ", ".join(sorted(required)[:8])
        raise ValueError(f"Missing TeleChat weights ({len(required)}): {sample}")
