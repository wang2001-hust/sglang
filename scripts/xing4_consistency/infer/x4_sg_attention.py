"""SP attention path from telechat_single.py. Track the first layer of every
stage instead of the two fixed PP2 boundaries, preserving the native cache IDs.
"""
import math

import torch
import torch_npu
from torch.nn import functional as F

from sglang.srt.layers.telechat_single import _ag, _agmm, _mmrs, _slice
from sglang.srt.layers.telechat_tp8_attention import _bnsd, _constants, _read_cache, _rotate
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from x4_layout import TP


def attention(attn, x, positions, batch, slots, tp, hcom, record, *, draft_layer=None):
    i = attn.layer_id if draft_layer is None else draft_layer
    rows = positions.numel()
    length = len(slots) if draft_layer is None else rows
    heads = attn.num_local_heads
    degree = 1 if tp is None else TP
    if heads != 128//degree or (tp is not None and attn.o_proj.reduce_results) or attn.quant_config is not None:
        raise ValueError(("unexpected attention shard", heads, degree))
    qkv = attn.fused_qkv_a_proj_with_mqa(x)[0]
    qa, kva, pe = qkv.split((1536, 512, 64), -1)
    qn = attn.q_a_layernorm(qa.contiguous())
    kn = attn.kv_a_layernorm(kva.contiguous())
    query_up = _agmm(qn, attn.q_b_proj, tp, hcom)
    current_kv = _agmm(kn, attn.kv_b_proj, tp, hcom)
    if record.active:
        record.project[i] = dict(mc2=hcom is not None, q_shape=list(query_up.shape),
                                 kv_shape=list(current_kv.shape), x_rows=x.size(0),
                                 ag=("npu_all_gather_base_mm" if hcom else ("linear" if tp is None else "HCCL+linear")),
                                 rs=("npu_mm_reduce_scatter_base" if hcom else ("linear" if tp is None else "linear+HCCL")),
                                 rs_extent=x.size(0)*degree, rs_start=0)
    if draft_layer is None and i == record.lm.model.start_layer:
        for key, tensor in (("qkv", qkv), ("q_norm", qn), ("kv_norm", kn),
                            ("q_up", query_up), ("kv_up", current_kv)):
            record.save(f"mla_{key}_{i}", tensor)
    q = query_up[:rows].view(rows, heads, 192)
    q_nope, q_pe = q.split((128, 64), -1)
    inv, mask = _constants(q.device, 64, float(attn.rope_theta))
    phase = positions.reshape(-1, 1).float() * inv
    angle = torch.cat([phase, phase], dim=-1).unsqueeze(1)
    cos, sin = angle.cos(), angle.sin()
    query = torch.cat([q_nope, _rotate(q_pe, cos, sin)], -1)
    k_pe = _rotate(_ag(pe.contiguous(), tp)[:rows, None], cos, sin)
    if draft_layer is None:
        pool = get_token_to_kv_pool()
        full_kn = _ag(kn, tp)[:rows, None]
        pool.set_kv_buffer(attn, batch.out_cache_loc[:rows], full_kn, k_pe)
        cached, cached_pe = _read_cache(pool, i, slots)
        cached = cached.view(length, 512)
        if not torch.equal(cached[-rows:], full_kn[:, 0]) or not torch.equal(cached_pe[-rows:], k_pe):
            raise RuntimeError("current KV readback disagrees with cache write")
        if record.active:
            record.project[i].update(kv_layer_id=i, kv_len=length, kv_readback=True,
                                     kv_dtype="BF16", cached_prefix=length-rows)
    else:
        # A separate complete, teacher-forced NextN prefill has no cached
        # history. Never overwrite the target worker's live KV slots.
        if slots is not None or batch is not None or not record.mtp_only:
            raise ValueError("bad standalone NextN prefill")
        cached_pe = k_pe
        record.project[i].update(kv_layer_id=None, kv_len=length, kv_readback=False,
                                 kv_dtype="BF16", cached_prefix=0)
    kv = current_kv[:rows]
    if length > rows:
        previous = attn.kv_b_proj(cached[:-rows])[0]
        kv = torch.cat((previous, kv), 0)
        query = torch.cat((query.new_zeros((length-rows, heads, 192)), query), 0)
    k_nope, value = kv.view(length, heads, 256).split((128, 128), -1)
    key = torch.cat([k_nope, cached_pe.expand(-1, heads, -1)], -1)
    context = torch_npu.npu_fusion_attention(
        _bnsd(query), _bnsd(key), _bnsd(value), heads, "BNSD",
        atten_mask=mask, scale=1.0 / math.sqrt(192), keep_prob=1.0,
        pre_tockens=2147483647, next_tockens=0, inner_precise=0, sparse_mode=2,
    )[0][0, :, -rows:, :].transpose(0, 1).contiguous().reshape(rows, heads*128)
    context = F.pad(context, (0, 0, 0, x.size(0)*degree - rows))
    if draft_layer is None and i == record.lm.model.start_layer:
        record.save(f"mla_context_{i}", context)
    # HCCL BF16 ReduceScatter can choose a different reduction order for
    # different destination lanes. In the fixed-length scorer reserve the
    # row's absolute slot in the original request, including in cached steps.
    # Holes are zero projections, never token IDs or keys. Re-shard the
    # *result* onto the current SP rows before any router sees an activation.
    if record.reserve and record.active:
        start = length - rows
        total = record.reserved_rows
        if not 0 <= start < length <= total or total % TP:
            raise ValueError(("invalid request reservation", start, length, total))
        if start or total != context.size(0):
            envelope = F.pad(context[:rows], (0, 0, start, total-length))
            reduced = _mmrs(envelope, attn.o_proj, tp, hcom)
            record.project[i].update(rs_extent=total, rs_start=start)
            live = _ag(reduced, tp)[start:length]
            live = F.pad(live, (0, 0, 0, context.size(0)-rows))
            return _slice(live, record.expected["lane"], x.size(0))
    return _mmrs(context, attn.o_proj, tp, hcom)


