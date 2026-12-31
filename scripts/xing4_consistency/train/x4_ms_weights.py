"""Dense parameter mapping used before TP/EP sharding."""
import re

import numpy as np


_GLOBAL = {
    "embedding.word_embeddings.weight": "embed.weight",
    "output_layer.weight": "head.weight",
    "final_layernorm.weight": "norm.weight",
    "hc_head.hc_base": "hc_head_base",
    "hc_head.hc_scale": "hc_head_scale",
    "hc_head.hc_fn.weight": "hc_head_fn",
}
_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "pre_mlp_layernorm.weight": "ffn_norm.weight",
    "self_attention.linear_qkv.weight": "attn.fused_qkv_a_proj.weight",
    "self_attention.q_layernorm.weight": "attn.q_norm.weight",
    "self_attention.k_layernorm.weight": "attn.kv_a_layernorm.weight",
    "self_attention.linear_qb.weight": "attn.q_b_proj.weight",
    "self_attention.linear_kvb.weight": "attn.kv_b_proj.weight",
    "self_attention.linear_proj.weight": "attn.wo_b.weight",
    "mlp.router.weight": "ffn.gate.weight",
    "mlp.router.tid2eid": "ffn.gate.tid2eid",
    "mlp.expert_bias": "ffn.gate.bias",
}
_ZERO = (
    ".tokens_per_expert",
    ".global_tokens_per_expert",
    ".ga_steps",
    ".max_logits_val",
)


def _source(name, shape, c, read):
    """Return a target-shaped numpy array, leaving precision to the parameter."""
    name = name.removeprefix("model.").removeprefix("decoder.")
    if name in _GLOBAL:
        return read(_GLOBAL[name])
    match = re.fullmatch(r"(mtp\.)?layers\.(\d+)\.(.+)", name)
    if not match:
        raise KeyError("unknown network parameter")
    mtp, i, key = match.groups()
    prefix = f"mtp.{i}." if mtp else f"layers.{i}."
    if mtp:
        if key in _GLOBAL:
            return read(prefix + _GLOBAL[key])
        if key in ("eh_proj.weight", "enorm.weight", "hnorm.weight"):
            return read(prefix + key)
        key = key.removeprefix("transformer_layer.")
    if key in _LAYER:
        return read(prefix + _LAYER[key])
    if key.endswith(_ZERO):
        return np.zeros(shape, dtype=np.float32)

    hc = re.fullmatch(r"(attn|ffn)_hc\.(.+)", key)
    if hc:
        stem = prefix + f"hc_{hc[1]}_"
        if hc[2] == "rms_weight":
            # Non-trainable unit gamma, initialized by MF reset_parameter().
            return np.ones(shape, dtype=np.float32)
        if hc[2].startswith("alpha_"):
            j = ("alpha_pre", "alpha_post", "alpha_res").index(hc[2])
            scales = read(stem + "scale")
            if scales.shape != (3,):
                raise ValueError(f"expected three HC scalars, got {scales.shape}")
            return scales[j : j + 1]
        return read(stem + {"mapping_proj.weight": "fn", "bias": "base"}[hc[2]])

    mlp = re.fullmatch(r"mlp\.(shared_experts\.)?linear_fc([12])\.weight", key)
    if mlp:
        stem = prefix + "ffn." + (mlp[1] or "")
        if mlp[2] == "2":
            return read(stem + "w2.weight")
        gate, up = read(stem + "w1.weight"), read(stem + "w3.weight")
        if c.get("telechat_hidden_act", c.get("hidden_act")) == "situ":
            return np.concatenate((gate, up), axis=0)
        # Ordinary MF MLP reshapes [..., 2F] to [..., F, 2].
        return np.stack((gate, up), axis=1).reshape(-1, gate.shape[1])

    raise KeyError(("unmapped parameter", name))
