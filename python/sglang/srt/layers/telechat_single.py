"""Diagnostic TeleChat V4 BF16 forward for a physical TP4 × PP2, EP4 mesh.

Selected only by scripts/xing4_single/sg_single.py. Keep SG's checkpoint
loader, rank groups, PP scheduler, cache pools, logits processor and sampler.
The sequence shard spans residuals, QKV compression, norms, routing and FFN.
All current real rows use the normal SGLang KV mapping; tail padding has no
cache slot, target, or attention key. No training tensors are inputs here.
"""
import math

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from torch.nn import functional as F

from sglang.srt.layers.telechat_situ import situ_glu
from sglang.srt.layers.telechat_tp8_attention import _bnsd, _constants, _read_cache, _rotate
from sglang.srt.layers.telechat_tp8_moe import _grouped, coefficients
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool
from sglang.srt.runtime_context import get_parallel

TP, EP, H, K, E = 4, 4, 7168, 8, 384


def _ag(local, group):
    if group is None:
        return local
    buf = local.new_empty((local.shape[0] * TP, *local.shape[1:]))
    dist.all_gather_into_tensor(buf, local.contiguous(), group=group)
    return buf


def _slice(x, lane, size):
    return x.narrow(0, lane * size, size).contiguous()


def _slots(batch, positions):
    if int(getattr(batch, "_original_batch_size", None) or batch.batch_size) != 1:
        raise ValueError("One serial request per PP batch required")
    m = positions.numel()
    length = int(batch.seq_lens[0].item())
    if not 0 < m <= length <= 256 or positions.tolist() != list(range(length-m, length)):
        raise ValueError("unexpected physical sequence")
    if batch.forward_mode.is_decode() and m != 1:
        raise ValueError("cached step must have one query")
    req = int(batch.req_pool_indices[0].item())
    slots = get_req_to_token_pool().req_to_token[req, :length].tolist()
    if len(set(slots)) != length or slots[-m:] != batch.out_cache_loc.reshape(-1)[:m].tolist():
        raise ValueError("invalid cache slot map")
    return slots


def _agmm(x, proj, tp, hcom):
    if hcom is None:
        return proj(_ag(x, tp))[0]
    return torch_npu.npu_all_gather_base_mm(x.contiguous(), proj.weight.t(), hcom, TP)[0]


def _mmrs(x, proj, tp, hcom):
    if tp is None:
        return proj(x.contiguous())[0]
    if hcom is None:
        partial = proj(x.contiguous())[0]
        local = x.new_empty((x.size(0) // TP, H))
        dist.reduce_scatter_tensor(local, partial.contiguous(), group=tp)
        return local
    return torch_npu.npu_mm_reduce_scatter_base(x.contiguous(), proj.weight.t(), hcom, TP)


def attention(attn, x, positions, batch, slots, tp, hcom, record):
    i = attn.layer_id
    rows, length = positions.numel(), len(slots)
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
    if i in (0, 4):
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
    pool = get_token_to_kv_pool()
    full_kn = _ag(kn, tp)[:rows, None]
    pool.set_kv_buffer(attn, batch.out_cache_loc[:rows], full_kn, k_pe)
    cached, cached_pe = _read_cache(pool, i, slots)
    cached = cached.view(length, 512)
    if not torch.equal(cached[-rows:], full_kn[:, 0]) or not torch.equal(cached_pe[-rows:], k_pe):
        raise RuntimeError("current KV readback disagrees with cache write")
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
    if i in (0, 4):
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


def slot_order(ids, k_major):
    """Return source indices in row-major coordinates for either stable order."""
    if not k_major:
        return torch.argsort(ids.reshape(-1).float(), stable=True)
    if ids.ndim!=2 or ids.shape[1]!=K or not ids.shape[0]:
        raise ValueError("invalid expert slots")
    rows = ids.shape[0]
    k_first = torch.argsort(ids.t().contiguous().reshape(-1).float(), stable=True)
    return (k_first % rows)*K + k_first//rows


def _expert_a2a(x, ids, probs, mlp, lane, group, record, i):
    """Rank-zero safe rows, stable dispatch, per-expert GMM, inverse A2A."""
    degree = record.expected["ep"]
    local_count = E//degree
    lane = dist.get_rank(group=group)
    if degree not in (4,8) or dist.get_world_size(group=group) != degree:
        raise ValueError("unsupported expert group")
    pads = E if lane == 0 else 0
    if pads:
        safe = torch.arange(E*K, device=ids.device, dtype=ids.dtype).view(E, K) % E
        ids = torch.cat((safe, ids), 0)
        probs = F.pad(probs, (0, 0, pads, 0))
        x = F.pad(x, (0, 0, pads, 0))
    flat = ids.reshape(-1).float()
    order = slot_order(ids, record.k_major)
    counts = torch.histc(flat, bins=E, min=0, max=E).to(torch.int32)
    dispatcher = mlp.experts.dispatcher
    if (type(dispatcher).__name__ != "AscendOpsDispatcher" or dispatcher.ep_group is not group
            or dispatcher.ep_rank != lane or dispatcher.ep_size != degree):
        raise ValueError("requires the layer's native Ascend Ops EP group")
    equal_splits = [local_count] * degree
    peer = dispatcher._alltoall_single(counts, equal_splits, equal_splits, group)
    sent = counts.view(degree, -1).sum(1).tolist()
    received = peer.view(degree, -1).sum(1).tolist()
    outgoing = x.index_select(0, order // K)
    incoming = dispatcher._alltoall_single(outgoing, received, sent, group)
    # The exchange delivers [sender, local_expert, row]. Move to
    # [local_expert, sender, row] without changing within-peer order.
    chunks = peer.cpu().numpy().reshape(degree, local_count)
    labels = np.repeat(np.tile(np.arange(local_count), degree), chunks.reshape(-1))
    perm = torch.tensor(np.argsort(labels, kind="stable"), dtype=torch.int64, device=x.device)
    sorted_rows = incoming.index_select(0, perm)
    ends = peer.view(degree, -1).sum(dim=0).cumsum(dim=0, dtype=torch.int64)
    w13, w2 = mlp.experts.w13_weight, mlp.experts.w2_weight
    if w13.shape != (local_count, 4096, H) or w2.shape != (local_count, H, 2048):
        raise ValueError(("unexpected expert shard", degree, w13.shape, w2.shape))
    def evaluate(rows, group_ends, a, b):
        proj = _grouped(rows, w13[a:b], group_ends)
        act = situ_glu(proj, mlp.config.activation_situ_beta,
                       mlp.config.activation_situ_linear_beta, use_fused=False)
        return _grouped(act, w2[a:b], group_ends)

    blocks = []
    if record.tile_six:
        # Only GMM geometry changes. All 384 experts and all four physical
        # senders/receivers remain active, including zero-weight safety rows.
        pieces, begin = [], 0
        totals = ends.tolist()
        first = lane * local_count
        for a in range(0, local_count, 6):
            b = a + 6
            stop = totals[b-1]
            relative = ends[a:b] - begin
            part = evaluate(sorted_rows[begin:stop], relative, a, b)
            if part.shape != (stop - begin, H) or part.dtype != torch.bfloat16:
                raise ValueError(("GMM tile", i, a, part.shape, part.dtype))
            pieces.append(part)
            blocks.append(dict(owner64=(first+a)//6, experts=[first+a, first+b],
                               first=begin, end=stop, ends=relative.tolist()))
            begin = stop
        local_out = torch.cat(pieces, 0)
    else:
        local_out = evaluate(sorted_rows, ends, 0, local_count)
    routed = torch.empty_like(incoming)
    routed.index_copy_(0, perm, local_out)
    returned = dispatcher._alltoall_single(routed, sent, received, group)
    slots = torch.empty_like(returned)
    slots.index_copy_(0, order, returned)
    y = (slots.view(*ids.shape, H) * probs.to(x.dtype).unsqueeze(-1)).sum(dim=1)[pads:]
    record.comm[i] = dict(send=sent, recv=received, safe=pads, ends=ends.tolist(),
                          chunks=chunks.T.reshape(-1).tolist(), ep_rank=lane, combined=True,
                          payload_shape=list(sorted_rows.shape), group=str(group.group_name))
    if record.tile_six:
        record.comm[i]["blocks"] = blocks
        if record.active and record.slot_proof:
            from slot_proof import observe
            record.data[f"order_{i}"] = order.to(torch.int32).cpu().numpy().copy()
            observe(record, i, sorted_rows, local_out)
        if getattr(record, "chain_now", False):
            from chain_common import payload
            from contract import array_hash
            record.data[f"order_{i}"] = order.to(torch.int32).cpu().numpy().copy()
            record.comm[i]["gmm_input"] = array_hash(payload(sorted_rows))
            record.comm[i]["gmm_output"] = array_hash(payload(local_out))
    return y


def _expert_local(x, ids, probs, mlp, record, i):
    """The PP8-only control has no expert collective or safe rows."""
    flat = ids.flatten().float()
    order = torch.argsort(flat, stable=True)
    counts = torch.histc(flat, bins=E, min=0, max=E).to(torch.int32)
    ends = counts.cumsum(0, dtype=torch.int64)
    sorted_rows = x.index_select(0, order // K)
    w13, w2 = mlp.experts.w13_weight, mlp.experts.w2_weight
    if w13.shape != (E, 4096, H) or w2.shape != (E, H, 2048):
        raise ValueError(("EP1", w13.shape, w2.shape))
    proj = _grouped(sorted_rows, w13, ends)
    act = situ_glu(proj, mlp.config.activation_situ_beta,
                   mlp.config.activation_situ_linear_beta, use_fused=False)
    experts = _grouped(act, w2, ends)
    slots = torch.empty_like(experts)
    weights = probs.flatten().index_select(0, order).to(experts.dtype)
    slots.index_copy_(0, order, experts * weights.unsqueeze(-1))
    record.comm[i] = dict(ends=ends.tolist(), safe=0, a2a=False, combined=True)
    return slots.reshape(*ids.shape, H).sum(dim=1)


def feed_forward(mlp, x, ids, group, lane, record, i, length):
    shared = mlp.shared_experts
    up = shared.gate_up_proj.weight
    down = shared.down_proj.weight
    if (mlp.num_fused_shared_experts or up.shape != (4096, H) or down.shape != (H, 2048)
            or mlp.gate.weight.dtype != torch.float32 or x.dtype != torch.bfloat16):
        raise ValueError(("separate replicated BF16 shared expert required",
                          up.shape, down.shape, mlp.gate.weight.dtype, x.dtype))
    degree = 1 if group is None else TP
    height = (length + degree - 1) // degree
    if record.active and record.align_gate:
        height = record.reserved_rows // degree
    padded = F.pad(x, (0, 0, 0, height - x.shape[0]))
    if getattr(record, "chain_now", False) and record.request_linear:
        from chain_common import S, BATCH, LOCAL_ROWS
        from contract import array_hash
        if padded.shape!=(LOCAL_ROWS,H) or i in record.gates:
            raise ValueError("unexpected batched gate")
        view = padded.reshape(S,BATCH,H)
        pieces = [mlp.gate(view[:,j].contiguous()) for j in range(BATCH)]
        logits = torch.stack(pieces,dim=1).reshape(LOCAL_ROWS,E)
        if logits.dtype!=torch.float32:
            raise ValueError("FP32 gate required")
        record.gates[i] = dict(rows=[S]*BATCH,logits=array_hash(logits.cpu().numpy()))
    else:
        logits = mlp.gate(padded)[:x.shape[0]]
    kwargs = {"input_ids": ids} if mlp.is_hash else {}
    top = mlp.topk(x, logits, **kwargs)
    selected = top.topk_ids.long()
    if selected.shape != (x.shape[0], K):
        raise ValueError("unexpected topk width")
    probs = coefficients(logits, selected, mlp.config.routed_scaling_factor)
    record.save(f"ids_{i}", selected, integer=True)
    record.save(f"scores_{i}", probs)
    record.save(f"raw_scores_{i}", top.topk_weights)
    if group is None:
        routed = _expert_local(x, selected, probs, mlp, record, i)
    else:
        routed = _expert_a2a(x, selected, probs, mlp, lane, group, record, i)
    shared_x = x
    if record.active and record.align_shared:
        shared_x = F.pad(x, (0, 0, 0, record.reserved_rows // degree - x.size(0)))
    shared_out = F.linear(situ_glu(F.linear(shared_x, up), mlp.config.activation_situ_beta,
                                   mlp.config.activation_situ_linear_beta, use_fused=False), down)[:x.size(0)]
    record.save(f"shared_{i}", shared_out)
    record.save(f"routed_{i}", routed)
    return routed + shared_out


@torch.no_grad()
def forward_model(model, input_ids, positions, forward_batch, input_embeds=None,
                  pp_proxy_tensors=None):
    """Stage local forward. The engine owns all inter-stage sends and receives."""
    p = get_parallel()
    record = model.x4_record
    degree = record.tp
    if getattr(record, "chain_now", False):
        if input_embeds is not None or pp_proxy_tensors is not None:
            raise ValueError("unexpected batched inputs")
        from chain_sg import forward
        return forward(model, input_ids, positions, forward_batch)
    if record.pipeline_only:
        if p.tp_size != 1 or p.moe_ep_size != 1 or p.pp_group.world_size != 8:
            raise ValueError("expected TP1 PP8 EP1")
        tp, ep, lane = None, None, 0
    elif record.dual:
        if (p.attn_dp_size,p.attn_tp_size,p.moe_ep_size,p.pp_group.world_size)!=(2,4,8,1):
            raise ValueError("unexpected DP/EP mesh")
        tp, ep, lane = p.attn_tp_group.device_group, p.moe_ep_group.device_group, p.attn_tp_rank
    else:
        tp, ep, lane = p.tp_group.device_group, p.moe_ep_group.device_group, p.tp_rank
    if input_embeds is not None or forward_batch.forward_mode.is_idle():
        raise ValueError("expected a single active text request")
    scheduled = positions.numel()
    rows = int(getattr(forward_batch, "_original_num_tokens", None) or scheduled)
    positions = positions[:rows]
    input_ids = input_ids[:rows]
    s = (rows + degree - 1) // degree
    slots = _slots(forward_batch, positions)
    record.slots = slots
    ids = F.pad(input_ids.reshape(-1), (0, s*degree-rows))
    local_ids = _slice(ids, lane, s)
    hcom = None
    if record.mc2:
        from sglang.srt.layers.layernorm_sp import _npu_hccl_comm_name
        if record.dual:
            hcom = tp._get_backend(torch.device("npu")).get_hccl_comm_name(p.attn_tp_group.rank)
        else:
            hcom = _npu_hccl_comm_name()
    if model.pp_group.is_first_rank:
        if pp_proxy_tensors is not None:
            raise ValueError("first PP stage received proxy")
        emb = model.embed_input_ids(ids)
        emb = _slice(emb, lane, s)
        record.save("embed", emb)
        x = emb[:, None, :].expand(s, 4, H).contiguous().view(s, 4*H)
    else:
        full = pp_proxy_tensors["hidden_states"]
        if full.shape != (s*degree, 4*H) or full.dtype != torch.float32:
            raise ValueError(("PP proxy", full.shape, full.dtype))
        x = _slice(full, lane, s)
        record.save("pp_in", x)
    for i in range(model.start_layer, model.end_layer):
        layer = model.layers[i]
        a, b = layer.attn_hc, layer.ffn_hc
        # Same unfused unit-gamma RMSNorm arithmetic as the TP8 control.
        a.tp8_reference = b.tp8_reference = True
        pre, res, post, _ = a.hc_pre(x, None, None)
        norm = layer.input_layernorm(pre)
        record.save(f"attn_norm_{i}", norm)
        attn = attention(layer.self_attn, norm, positions, forward_batch, slots, tp, hcom, record)
        record.save(f"attn_{i}", attn)
        x = a.hc_post(attn, x, res, post)
        record.save(f"post_attn_{i}", x)
        pre, res, post, _ = b.hc_pre(x, None, None)
        norm = layer.post_attention_layernorm(pre)
        record.save(f"ffn_norm_{i}", norm)
        output = feed_forward(layer.mlp, norm, local_ids, ep, lane, record, i, len(slots))
        record.save(f"ffn_{i}", output)
        x = b.hc_post(output, x, res, post)
        record.save(f"layer_{i}", x)
    if not model.pp_group.is_last_rank:
        record.save("pp_out", x)
        # Scheduler.send_tensor_dict shards this replicated envelope along TP.
        return PPProxyTensors({"hidden_states": _ag(x, tp)})
    norm = model.norm(model.hc_head(x.reshape(s, 4, H)))
    record.save("norm", norm)
    return _ag(norm, tp)[:scheduled]
