"""Build an actual PyNative GPTModel stage from a pinned BF16 checkpoint."""
import os


def make_model(c, *, layer_start=0, layer_end=None):
    """Build the real PyNativeTeleChatV4ForCausalLM decoder and LM head.

    The checkpoint is already in inference layout. Map its explicit
    dimensions back to MLATransformerConfig, the object passed to GPTModel in
    modeling_telechat_v4_pynative.py. This avoids reapplying the training YAML
    defaults (notably the dense MLP width and routing score function).
    """
    os.environ.setdefault("HYPER_PARALLEL_PLATFORM", "mindspore")
    import mindspore as ms
    from mindformers.parallel_core.transformer_config import MLATransformerConfig
    from mindformers.pynative.base_models.gpt.gpt_layer_specs import (
        get_gpt_decoder_block_spec,
    )
    from mindformers.pynative.base_models.gpt.gpt_model import GPTModel

    if ms.get_context("mode") != ms.PYNATIVE_MODE:
        raise RuntimeError(
            "Set ms.set_context(mode=ms.PYNATIVE_MODE) before make_model"
        )
    if c.get("experimental_attention_variant") not in (None, "mla"):
        raise ValueError("This reference is for TeleChat4 MLA, not CSA or DSA")
    if c.get("tie_word_embeddings", False):
        raise ValueError(
            "The alignment checkpoint has independent embed and head weights"
        )

    rope = c.get("rope_scaling") or c["rope_parameters"]
    original_context = int(rope["original_max_position_embeddings"])
    hc = c.get("enable_hyper_connections", True)
    # One trajectory per batch, right-padded only. The worker verifies native
    # causal masking over the padded extent and excludes the tail when scoring.
    cfg = MLATransformerConfig(
        seq_length=max(2048, original_context),
        max_position_embeddings=original_context,
        num_layers=c["num_hidden_layers"],
        hidden_size=c["hidden_size"],
        vocab_size=c["vocab_size"],
        actual_vocab_size=c["vocab_size"],
        num_attention_heads=c["num_attention_heads"],
        num_query_groups=c["num_key_value_heads"],
        ffn_hidden_size=c["intermediate_size"],
        compute_dtype="bfloat16",
        params_dtype="bfloat16",
        embedding_params_dtype="bfloat16",
        layernorm_compute_dtype="float32",
        rotary_dtype="float32",
        softmax_compute_dtype="float32",
        normalization="RMSNorm",
        layernorm_epsilon=c["rms_norm_eps"],
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        add_qkv_bias=False,
        gated_linear_unit=True,
        hidden_act=c.get("telechat_hidden_act") or c["hidden_act"],
        activation_situ_beta=c.get("activation_situ_beta", 4.0),
        activation_situ_linear_beta=c.get("activation_situ_linear_beta", 25.0),
        activation_func_clamp_value=c.get("swiglu_limit"),
        multi_latent_attention=True,
        experimental_attention_variant="mla",
        mla_qkv_concat=True,
        qk_layernorm=True,
        q_lora_rank=c["q_lora_rank"],
        kv_lora_rank=c["kv_lora_rank"],
        qk_head_dim=c["qk_nope_head_dim"],
        qk_pos_emb_head_dim=c["qk_rope_head_dim"],
        v_head_dim=c["v_head_dim"],
        use_flash_attention=True,
        use_attn_mask_compression=True,
        use_eod_attn_mask_compression=False,
        position_embedding_type="rope"
        if rope.get("rope_type") == "default"
        else "yarn",
        # MF's MLA path rearranges the adjacent pairs before NeoX rotation.
        rotary_interleaved=False,
        apply_rope_fusion=False,
        rotary_base=c["rope_theta"],
        rotary_scaling_factor=rope["factor"],
        beta_fast=rope.get("beta_fast", 32),
        beta_slow=rope.get("beta_slow", 1),
        mscale=rope["mscale"],
        mscale_all_dim=rope["mscale_all_dim"],
        first_k_dense_replace=c["first_k_dense_replace"],
        num_moe_experts=c["n_routed_experts"],
        moe_ffn_hidden_size=c["moe_intermediate_size"],
        shared_expert_num=c["n_shared_experts"],
        moe_shared_expert_intermediate_size=c["moe_shared_expert_intermediate_size"],
        moe_n_hash_layers=c["num_hash_layers"],
        moe_router_topk=c["num_experts_per_tok"],
        moe_router_topk_scaling_factor=c["routed_scaling_factor"],
        moe_router_score_function=c["scoring_func"],
        norm_topk_prob=c["norm_topk_prob"],
        moe_router_enable_expert_bias=c["moe_router_enable_expert_bias"],
        moe_router_dtype="float32",
        moe_router_force_expert_balance=False,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_permute_fusion=False,
        # The native router applies jitter even in eval if it is non-zero.
        moe_input_jitter_eps=0.0,
        moe_aux_loss_coeff=0.0,
        enable_hyper_connections=hc,
        enable_hc_head=c["enable_hc_head"],
        num_residual_streams=c["hc_mult"],
        mhc_sinkhorn_iterations=c["hc_sinkhorn_iters"],
        mhc_layernorm_epsilon=c["hc_eps"],
        hc_sinkhorn_clamp=c.get("hc_sinkhorn_clamp"),
        mhc_megatron_compatibility=c.get("mhc_megatron_compatibility", False),
        use_fused_mhc=c.get("use_fused_mhc", False),
        enable_cmhc=c["enable_cmhc"],
        cmhc_gamma=c.get("cmhc_gamma", 1.0),
        cmhc_gamma_num_layers=c.get("cmhc_gamma_num_layers", 2),
        mtp_share_parameters=c["mtp_share_parameters"],
        mtp_num_layers=c.get("num_nextn_predict_layers", 0),
        # TeleChat4 maps the pinned training declaration mtp_loss_factor
        # to this field. The exported HF checkpoint carries no trainer loss.
        mtp_loss_scaling_factor=0.1,
        mtp_enable_hyper_connections=c.get("mtp_enable_hyper_connections", False),
        chunk_loss_num=1,
    )
    model = GPTModel(
        config=cfg,
        transformer_layer_spec=get_gpt_decoder_block_spec(cfg),
        vocab_size=cfg.vocab_size,
        max_sequence_length=cfg.max_position_embeddings,
        position_embedding_type=cfg.position_embedding_type,
        rotary_percent=1.0,
        rotary_base=cfg.rotary_base,
        rope_scaling=False,
        layer_start=layer_start,
        layer_end=layer_end,
    )
    # GPTModel normally uses the trainer's delayed initialization. These
    # non-learned buffers have no entries in the exported checkpoint.
    for name, param in model.parameters_and_names():
        if name.endswith(".rms_weight"):
            param.set_data(ms.ops.ones_like(param))
        elif name.endswith(
            (".tokens_per_expert", ".global_tokens_per_expert", ".ga_steps")
        ):
            param.set_data(ms.ops.zeros_like(param))
    model.set_train(True)
    model.return_logits = True
    return model
