"""Stage-local SP/EP adaptation. The SGLang scheduler owns live PP and KV state."""
import torch
import torch.nn.functional as F

import cmhc_hooks as mhc
from sglang.srt.layers.layernorm_sp import _npu_hccl_comm_name
from sglang.srt.layers.telechat_single import _ag, _slice, _slots, feed_forward
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.runtime_context import get_parallel
from x4_layout import H, MULT, TP, require
from x4_sg_attention import attention


@torch.no_grad()
def forward_model(model, input_ids, positions, forward_batch, input_embeds=None,
                  pp_proxy_tensors=None):
    record = model.x4_record
    p = get_parallel()
    tp, ep, lane = p.tp_group.device_group, p.moe_ep_group.device_group, p.tp_rank
    require(input_embeds is None and not forward_batch.forward_mode.is_idle(),
            "one active text request required")
    scheduled = positions.numel()
    rows = int(getattr(forward_batch, "_original_num_tokens", None) or scheduled)
    positions = positions[:rows]
    size = (rows+TP-1)//TP
    slots = _slots(forward_batch, positions)
    record.slots = slots
    ids = F.pad(input_ids[:rows].reshape(-1), (0, size*TP-rows))
    local_ids = _slice(ids, lane, size)
    hcom = _npu_hccl_comm_name()
    require(hcom, "need TP HCCL name for MC2")
    if model.pp_group.is_first_rank:
        require(pp_proxy_tensors is None, "unexpected first PP proxy")
        if record.active and record.shift:
            x = record.resume_residual(size, input_ids.device)
            record.save("pp_in", x)
        else:
            emb = _slice(model.embed_input_ids(ids), lane, size)
            record.save("embed", emb)
            x = emb[:, None, :].expand(size, MULT, H).contiguous().view(size, MULT*H)
    else:
        full = pp_proxy_tensors["hidden_states"]
        require(full.shape == (size*TP, MULT*H) and full.dtype == torch.bfloat16,
                ("bad PP proxy", full.shape, full.dtype))
        x = _slice(full, lane, size)
        record.save("pp_in", x)
    for local in range(model.start_layer, model.end_layer):
        i = local + record.shift
        layer = model.layers[local]
        require(layer.self_attn.layer_id == local, ("KV layer id", i, local))
        pre, res, post, _ = mhc.pre_sg(record, layer.attn_hc, x, "attn", i)
        norm = layer.input_layernorm(pre)
        record.save(f"attn_norm_{i}", norm)
        attn = attention(layer.self_attn, norm, positions, forward_batch, slots, tp, hcom, record)
        if record.active and record.shift:
            record.project[i] = record.project.pop(local)
        record.save(f"attn_{i}", attn)
        x = mhc.post_sg(record, attn, x, res, post)
        record.save(f"post_attn_{i}", x)
        pre, res, post, _ = mhc.pre_sg(record, layer.ffn_hc, x, "ffn", i)
        norm = layer.post_attention_layernorm(pre)
        record.save(f"ffn_norm_{i}", norm)
        output = feed_forward(layer.mlp, norm, local_ids, ep, lane, record, i, len(slots))
        record.save(f"ffn_{i}", output)
        x = mhc.post_sg(record, output, x, res, post)
        record.save(f"layer_{i}", x)
    if not model.pp_group.is_last_rank:
        record.save("pp_out", x)
        return PPProxyTensors({"hidden_states": _ag(x, tp)})
    if not record.terminal:
        # Only this four-stream BF16 producer tensor crosses the disk boundary.
        # The local readout below keeps the engine's scheduler alive. Neither
        # its sampled tokens nor any of its scores become next-wave inputs.
        record.save("pp_out", x)
        if record.active:
            record.publish_residual(x)
    norm = model.norm(model.hc_head(x.reshape(size, MULT, H)))
    if record.terminal:
        record.save("norm", norm)
    full_norm = _ag(norm, tp)[:scheduled]
    if record.active and record.mtp:
        record.trunk.append(full_norm[:rows].detach().clone())
    return full_norm
