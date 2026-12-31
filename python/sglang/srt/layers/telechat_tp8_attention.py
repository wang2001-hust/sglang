"""Eager BF16 attention for the Xing4 TP8 single-request comparison.

This path uses MindFormers' unabsorbed Q/K/V and half-layout rotary lanes.
The cache still holds compressed KV and rotated K in SGLang's own slots.
Use this path for the entire request, including prefill. Its rotary layout
is incompatible with an interleaved cache written by the default backend.
"""

import math
from functools import lru_cache

import numpy as np
import torch
import torch_npu

from sglang.srt.hardware_backend.npu.attention.mla_cache import gather_mla_cache_tokens
from sglang.srt.hardware_backend.npu.attention.mla_preprocess import is_fia_nz
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_parallel


@lru_cache(maxsize=8)
def _constants(device, dim, theta):
    # Match RotaryEmbedding._inv_freq_np before computing angles on the NPU.
    inverse = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    inv_freq = torch.as_tensor(inverse, dtype=torch.float32, device=device)
    mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=device), 1)
    return inv_freq, mask


def _rotate(x, cos, sin):
    # MF ApplyRotaryPosEmb with multi_latent_attention=True,
    # rotary_interleaved=False, apply_rope_fusion=False, rotary_dtype=float32.
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    half = torch.cat((even, odd), dim=-1)
    rotated = torch.cat((-odd, even), dim=-1)
    return (half * cos + rotated * sin).to(x.dtype)


def _read_cache(pool, layer_id, slots):
    """Read exactly the mapped tokens, including noncontiguous physical pages."""
    latent = pool.get_key_buffer(layer_id)
    rotary = pool.get_value_buffer(layer_id)
    if latent.dtype != torch.bfloat16 or rotary.dtype != torch.bfloat16:
        raise ValueError("Xing4 TP8 attention requires a BF16 MLA cache")
    if latent.ndim != 4 or latent.shape[:3] != rotary.shape[:3]:
        raise ValueError(f"Unexpected NPU MLA cache {latent.shape}, {rotary.shape}")
    page_size = latent.shape[1]
    pages, rows = {}, []
    for loc in slots:
        page, offset = divmod(loc, page_size)
        if not 0 <= page < latent.shape[0]:
            raise IndexError(f"Invalid MLA slot {loc}")
        page_index = pages.setdefault(page, len(pages))
        rows.append(page_index * page_size + offset)
    block_ids = torch.tensor(list(pages), dtype=torch.int64, device=latent.device)
    indices = torch.tensor(rows, dtype=torch.int64, device=latent.device)
    return tuple(
        gather_mla_cache_tokens(buf, block_ids, indices, is_nz=is_fia_nz())
        for buf in (latent, rotary)
    )


def _request_slots(batch, positions, rows):
    mode = batch.forward_mode
    if batch.req_pool_indices.numel() != 1 or batch.seq_lens.numel() != 1:
        raise ValueError("Xing4 TP8 comparison supports exactly one request")
    length = int(batch.seq_lens.item())
    if mode.is_decode():
        if rows != 1 or length < 2:
            raise ValueError("Expected a single cached decode token after prefill")
    elif not mode.is_extend() or mode.is_target_verify() or length != rows:
        raise ValueError("Expected full prefill without prefix reuse or speculation")
    if positions.reshape(-1).tolist() != list(range(length - rows, length)):
        raise ValueError("Noncontiguous or padded Xing4 attention positions")
    req = int(batch.req_pool_indices.item())
    slots = get_req_to_token_pool().req_to_token[req, :length].tolist()
    if (len(slots) != length or len(set(slots)) != length
            or slots[-rows:] != batch.out_cache_loc.reshape(-1).tolist()):
        raise ValueError("Request mapping disagrees with MLA cache write slots")
    return slots


def _bnsd(x):
    return x.transpose(0, 1).unsqueeze(0).contiguous()


def forward(attn, positions, hidden_states, forward_batch):
    """Return a row-parallel O partial. The existing attention boundary sums it."""
    parallel = get_parallel()
    heads = attn.num_local_heads
    if (parallel.attn_tp_size != 8 or parallel.attn_dp_size != 1
            or parallel.attn_cp_size != 1 or attn.dcp_size != 1
            or attn.o_proj.reduce_results or attn.quant_config is not None
            or hidden_states.dtype != torch.bfloat16 or heads != 16):
        raise ValueError("Expected Xing4 BF16 TP8 with unsharded token rows")
    if (attn.q_lora_rank, attn.kv_lora_rank, attn.qk_nope_head_dim,
            attn.qk_rope_head_dim, attn.v_head_dim) != (1536, 512, 128, 64, 128):
        raise ValueError("Unexpected Xing4 MLA geometry")
    rows = positions.numel()
    slots = _request_slots(forward_batch, positions, rows)
    length = len(slots)
    if hidden_states.shape != (rows, attn.hidden_size):
        raise ValueError(f"Expected all TP8 token rows, received {hidden_states.shape}")

    qkv = attn.fused_qkv_a_proj_with_mqa(hidden_states)[0]
    q_a, kv_a, k_pe = qkv.split(
        (attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim), -1
    )
    q = attn.q_b_proj(attn.q_a_layernorm(q_a.contiguous()))[0]
    q = q.view(rows, heads, attn.qk_head_dim)
    q_nope, q_pe = q.split((attn.qk_nope_head_dim, attn.qk_rope_head_dim), -1)
    inv_freq, mask = _constants(q.device, attn.qk_rope_head_dim, float(attn.rope_theta))
    phase = positions.reshape(-1, 1).float() * inv_freq
    phase = torch.cat((phase, phase), dim=-1).unsqueeze(1)
    cos, sin = phase.cos(), phase.sin()
    query = torch.cat((q_nope, _rotate(q_pe, cos, sin)), dim=-1)
    kv_norm = attn.kv_a_layernorm(kv_a.contiguous()).unsqueeze(1)
    k_pe = _rotate(k_pe.unsqueeze(1), cos, sin)
    pool = get_token_to_kv_pool()
    pool.set_kv_buffer(attn, forward_batch.out_cache_loc, kv_norm, k_pe)
    cached, cached_pe = _read_cache(pool, attn.layer_id, slots)
    cached = cached.reshape(length, attn.kv_lora_rank)
    # Call the current rows last so TPCapture's kv_up hook records precisely
    # the newly consumed tokens, like the other projection hooks.
    if length > rows:
        old = attn.kv_b_proj(cached[:-rows])[0]
        new = attn.kv_b_proj(cached[-rows:])[0]
        kv = torch.cat((old, new), dim=0)
    else:
        kv = attn.kv_b_proj(cached)[0]
    kv = kv.view(length, heads, attn.qk_nope_head_dim + attn.v_head_dim)
    k_nope, value = kv.split((attn.qk_nope_head_dim, attn.v_head_dim), -1)
    key = torch.cat((k_nope, cached_pe.expand(-1, heads, -1)), dim=-1)

    # Use the same square BNSD causal FlashAttentionScore geometry as training.
    # Earlier query outputs are discarded. Only K and V carry prefix information.
    # The extra work is deliberate in this diagnostic single-request path.
    if length > rows:
        padding = query.new_zeros((length - rows, heads, attn.qk_head_dim))
        query = torch.cat((padding, query), dim=0)
    context = torch_npu.npu_fusion_attention(
        _bnsd(query), _bnsd(key), _bnsd(value), heads, "BNSD",
        atten_mask=mask, scale=1.0 / math.sqrt(attn.qk_head_dim),
        keep_prob=1.0, pre_tockens=2147483647, next_tockens=0,
        inner_precise=0, sparse_mode=2,
    )[0]
    context = context[0, :, -rows:, :].transpose(0, 1).contiguous()
    return attn.o_proj(context.reshape(rows, heads * attn.v_head_dim))[0]
