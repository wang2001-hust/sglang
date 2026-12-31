"""Xing4 BF16 eager MoE for the TP8, EP1 forward comparison.

The decoder boundary owns the single TP reduction after both local branches.
The checkpoint uses contiguous gate and up halves within each TP shard.
"""

import torch
from torch.nn import functional as F

from sglang.srt.layers.telechat_situ import situ_glu


def _grouped(x, weight, ends):
    # SG's unquantized NPU weights are [expert, out, in]. Keep the transpose
    # as a view, as in the Ascend runner, including for NZ-backed parameters.
    return torch.ops.npu.npu_grouped_matmul(
        x=[x],
        weight=[weight.transpose(1, 2)],
        group_list=ends,
        group_list_type=0,
        group_type=0,
        split_item=3,
        output_dtype=x.dtype,
    )[0]


def _route(mlp, hidden_states, input_ids, forward_batch):
    # The one-row FP32 GEMM can use a different reduction tree from a full
    # prefix. Match the causal prefix height for the gate projection only.
    # Padding must never enter TopK, the hash lookup, or dispatch.
    if forward_batch.forward_mode.is_decode():
        length = int(forward_batch.seq_lens.item())
        if hidden_states.shape[0] != 1 or length < 2:
            raise ValueError("Expected one cached decode token")
        gate_input = F.pad(hidden_states, (0, 0, length - 1, 0))
        logits = mlp.gate(gate_input)[-1:]
    else:
        logits = mlp.gate(hidden_states)
    kwargs = {}
    if mlp.is_hash:
        if input_ids is None or input_ids.numel() != hidden_states.shape[0]:
            raise ValueError("Xing4 TP8 hash routing requires one token ID per FFN row")
        kwargs["input_ids"] = input_ids.reshape(-1)

    # Let the model choose its own experts and keep the normal TopK hooks.
    # The correction bias participates in selection only. Recompute the
    # effective coefficients from unbiased FP32 logits: the NPU TopK kernel
    # may fold the route scale or use a different normalization order.
    selected = mlp.topk(hidden_states, logits, **kwargs)
    ids = selected.topk_ids.long()
    if ids.shape != (hidden_states.shape[0], 8):
        raise ValueError(f"Unexpected Xing4 selected expert shape {ids.shape}")
    return ids, coefficients(logits, ids, mlp.config.routed_scaling_factor)


def coefficients(logits, ids, scale):
    scores = logits.float().sigmoid().gather(1, ids)
    weights = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * scale


def forward(mlp, hidden_states, forward_batch, input_ids_global):
    """Return the local BF16 partial expected by the SG decoder FFN boundary."""
    if hidden_states.ndim != 2 or hidden_states.shape[1] != 7168:
        raise ValueError(f"Unexpected Xing4 FFN input shape {hidden_states.shape}")
    if hidden_states.shape[0] == 0:
        return hidden_states
    if mlp.tp_size != 8 or mlp.moe_ep_size != 1 or mlp.num_fused_shared_experts:
        raise ValueError("Xing4 comparison requires TP8, EP1 and separate shared FFN")
    shared = mlp.shared_experts
    w13 = mlp.experts.w13_weight
    w2 = mlp.experts.w2_weight
    gate_up = shared.gate_up_proj.weight
    down = shared.down_proj.weight
    if (
        w13.shape != (384, 512, 7168)
        or w2.shape != (384, 7168, 256)
        or gate_up.shape != (512, 7168)
        or down.shape != (7168, 256)
    ):
        raise ValueError(
            f"Unexpected Xing4 TP8 weight shapes: {w13.shape}, {w2.shape}, "
            f"{gate_up.shape}, {down.shape}"
        )
    if mlp.gate.weight.dtype != torch.float32 or any(
        t.dtype != torch.bfloat16 for t in (hidden_states, w13, w2, gate_up, down)
    ):
        raise TypeError("Xing4 requires an FP32 router and BF16 activations and FFNs")
    if mlp.is_hash and input_ids_global is None:
        input_ids_global = forward_batch.input_ids
    ids, weights = _route(mlp, hidden_states, input_ids_global, forward_batch)
    beta = mlp.config.activation_situ_beta
    linear_beta = mlp.config.activation_situ_linear_beta

    # Match GroupedMLP.permute: stable expert grouping, preserving all 384
    # cumulative offsets, including empty experts. Each slot is unique.
    flat = ids.reshape(-1).float()
    order = torch.argsort(flat, dim=0, stable=True)
    counts = torch.histc(flat, bins=384, min=0, max=384)
    ends = counts.to(torch.int32).cumsum(dim=0, dtype=torch.int64)
    rows = hidden_states.index_select(0, order // ids.shape[1])
    projected = _grouped(rows, w13, ends)
    activated = situ_glu(projected, beta, linear_beta, use_fused=False)
    expert_out = _grouped(activated, w2, ends)

    # Non-fused MindFormers unpermute casts probabilities before the product,
    # rounds the product to BF16, then sums in original top-k slot order.
    probs = weights.reshape(-1).index_select(0, order).to(expert_out.dtype)
    slots = torch.empty_like(expert_out)
    slots.index_copy_(0, order, expert_out * probs.unsqueeze(-1))
    routed = slots.reshape(*ids.shape, hidden_states.shape[1]).sum(dim=1)
    shared_up = F.linear(hidden_states, gate_up)
    shared_act = situ_glu(shared_up, beta, linear_beta, use_fused=False)
    return F.linear(shared_act, down) + routed
