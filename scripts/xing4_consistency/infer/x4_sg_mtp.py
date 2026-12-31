"""Optional standalone, shifted NextN prefill inside the target's final TP group.

This observes a frozen trajectory at positions 0..n-2 using the SGLang
target's own live post-norm rows. It does not perform EAGLE proposal or
verification, read another framework, or change target KV/sampling state.
"""
from __future__ import annotations

from copy import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from x4_layout import E, ENVELOPE, EP, H, MULT, TP, V, labels, array_hash, digest, require, write
from x4_sg_load import Samples, draft_scope, is_owned


def construct_draft(cap):
    from sglang.srt.models.telechat_v4 import TeleChatV4ForCausalLMNextN
    cfg = copy(cap.lm.config)
    cfg.architectures = ["TeleChatV4ForCausalLMNextN"]
    cfg.num_hidden_layers = n = cap.config["metadata"]["layers"]
    cfg.cmhc_gamma_num_layers = cap.config["gamma_layers"]
    # The training-side sharing flag is not a declared TeleChatV4Config
    # dataclass field. Verify it from the pinned checkpoint, and reject any
    # contradictory runtime override if Transformers preserved the extra key.
    shared = cap.config["mtp_share_parameters"]
    require(shared is True and getattr(cfg, "mtp_share_parameters", shared) is True
            and cfg.num_nextn_predict_layers == 1
            and cfg.mtp_enable_hyper_connections and cfg.enable_hc_head, "NextN config")
    (cap.path/"mtp").mkdir(mode=0o700)
    # Keep the NextN module external to the target's parameter inventory.
    # SGLang supplies the active target device/dtype during model construction.
    with draft_scope(cap.info) as group:
        draft = TeleChatV4ForCausalLMNextN(cfg, quant_config=None)
        require(draft.pp_group is group, "NextN captured target PP group")
    require(draft.num_fused_shared_experts == 0 and not draft.model.decoder.mlp.is_hash
            and draft.model.rot_weight is None and draft.model.embed_tokens.tp_size == TP,
            "NextN expert/embedding mode")
    cap.draft = draft.eval()
    cap.draft_view = SimpleNamespace(start_layer=n, end_layer=n+1, layers={n: draft.model.decoder})
    cap.draft_info = dict(
        model=type(draft).__name__, decoder=type(draft.model.decoder).__name__,
        mode="teacher_forced_nextn_prefill", speculative=False, layer=n, tp=TP, ep=EP,
        pp=group.world_size, pp_ranks=list(group.ranks),
        source="live_sglang_target_norm", shared_head=True, same_checkpoint_embedding=True,
        code={str(p): digest(p.read_bytes()) for p in
              {Path(inspect.getfile(obj)) for obj in (type(draft), draft.model._project_with_target_hidden,
                                                       run_draft, type(draft.logits_processor))}})


@torch.no_grad()
def load_draft(cap, bank, keys):
    with draft_scope(cap.info) as group:
        require(cap.draft.pp_group is group, "NextN group changed before load")
        return _load_draft(cap, bank, keys)


def _load_draft(cap, bank, keys):
    import sglang.srt.model_loader.telechat_weights as tw
    import sglang.srt.models.deepseek_common.deepseek_weight_loader as dw
    from sglang.srt.model_loader.loader import DefaultModelLoader
    draft = cap.draft
    require("embed.weight" in keys and all(k == "embed.weight" or k.startswith("mtp.0.")
                                           for k in keys), "NextN input inventory")
    n = cap.draft_info["layer"]
    samples = Samples(dict(cap.info, layers=[n]))
    current = bank.read("embed.weight", raw=True)
    consumed = current.nbytes
    embed = draft.model.embed_tokens
    parameter = embed.weight
    embed.weight_loader(parameter, torch.from_numpy(current.view("<i2")).view(torch.bfloat16))
    del current
    get_keys, async_load = tw._required_keys, dw.should_async_load
    expected = {k for k in get_keys(draft, True) if is_owned(k, cap.info["experts"])}
    require(sum(".experts." in k for k in expected) == 3*E//EP, "NextN EP owner keys")

    def tensors():
        nonlocal consumed
        for key, (_, _, _, _, kind) in bank.keys.items():
            if key not in keys or key == "embed.weight":
                continue
            value = bank.read(key, raw=kind == "BF16")
            consumed += value.nbytes
            samples.add(key.replace("mtp.0.", f"layers.{n}."), value)
            tensor = (torch.from_numpy(value.view("<i2")).view(torch.bfloat16)
                      if kind == "BF16" else torch.from_numpy(value))
            yield key, tensor

    def local_required(model, is_nextn):
        require(model is draft and is_nextn, "unexpected NextN model")
        return expected

    try:
        tw._required_keys = local_required
        dw.should_async_load = lambda tensor: False
        draft.load_weights(tensors())
    finally:
        tw._required_keys, dw.should_async_load = get_keys, async_load
    require(draft._telechat_loaded and keys <= bank.used, "NextN partial checkpoint")
    DefaultModelLoader.postprocess_weights(draft, parameter.device)
    # Assign after postprocessing: never repack or mutate the target's head.
    draft.lm_head = cap.lm.lm_head
    require(draft.lm_head.weight is cap.lm.lm_head.weight, "shared LM head")
    cap.draft_info.update(consumed=len(keys), mapped=len(expected), read_bytes=consumed)
    cap.source_samples.update(samples.expected())
    return consumed


class DraftObservation:
    active = mtp_only = reserve = align_gate = align_shared = k_major = tile_six = slot_proof = True
    chain_now = False
    reserved_rows = ENVELOPE

    def __init__(self, cap):
        self.expected = cap.info
        self.mhc_bridge, self.mhc_post = cap.mhc_bridge, cap.mhc_post
        self.project, self.comm, self.data = {}, {}, {}

    def save(self, key, x, integer=False):
        require(key not in self.data, ("duplicate NextN field", key))
        array = x.detach().to("cpu", dtype=torch.int32 if integer else torch.float32, copy=True)
        array = array.reshape(array.shape[0], -1).numpy()
        require(np.isfinite(array).all(), ("nonfinite NextN tensor", key))
        self.data[key] = array


@torch.no_grad()
def run_draft(cap, case):
    from sglang.srt.layers.layernorm_sp import _npu_hccl_comm_name
    from sglang.srt.layers.logits_processor import LogitsMetadata
    from sglang.srt.layers.telechat_single import _ag, _slice, feed_forward
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from x4_sg_attention import attention
    obs, model = DraftObservation(cap), cap.draft.model
    i = cap.draft_info["layer"]
    before = cap.mhc.start()
    p = get_parallel()
    group, ep, lane = p.tp_group.device_group, p.moe_ep_group.device_group, p.tp_rank
    base = labels(case)
    count = len(base["tokens"])-1
    hidden = torch.cat(cap.trunk, 0)
    require(hidden.shape == (count+1, H) and hidden.dtype == torch.bfloat16 and count >= 2,
            ("target hidden rows", hidden.shape, hidden.dtype))
    # Mirror training's shifted input: the last real target row is paired
    # with token zero. Only the preceding n-1 positions are scored.
    size = ENVELOPE//TP
    shifted = np.pad(base["tokens"][1:], (0, ENVELOPE-count))
    obs.data["mtp_shifted_ids"] = shifted
    ids = torch.tensor(shifted, device=hidden.device, dtype=torch.long)
    positions = torch.arange(ENVELOPE, device=hidden.device, dtype=torch.long)
    local_ids = _slice(ids, lane, size)
    own = _slice(F.pad(hidden, (0, 0, 0, ENVELOPE-hidden.size(0))), lane, size)
    emb = _slice(model.embed_tokens(ids), lane, size)
    obs.save("mtp_embed", emb)
    obs.save("mtp_target_norm", own)
    # Execute the NextN implementation's E/H fusion using our own target's
    # live hidden states. The spec_info adapter provides precisely this field.
    taps = []
    for name in ("enorm", "hnorm", "eh_proj"):
        def observe(module, args, out, tag=name):
            obs.save("mtp_"+tag, out)
        taps.append(getattr(model, name).register_forward_hook(observe))
    try:
        projected = model._project_with_target_hidden(
            emb, forward_batch=SimpleNamespace(spec_info=SimpleNamespace(hidden_states=own)))
    finally:
        for hook in taps:
            hook.remove()
    require(projected.shape == (size, H) and projected.dtype == torch.bfloat16, "NextN E/H shape")
    layer = model.decoder
    x = projected[:, None, :].expand(size, MULT, H).contiguous().reshape(size, MULT*H)
    pre, res, post, _ = cap.mhc.pre_sg(obs, layer.attn_hc, x, "attn", i)
    norm = layer.input_layernorm(pre)
    obs.save(f"attn_norm_{i}", norm)
    attn = attention(layer.self_attn, norm, positions, None, None, group,
                     _npu_hccl_comm_name(), obs, draft_layer=i)
    obs.save(f"attn_{i}", attn)
    x = cap.mhc.post_sg(obs, attn, x, res, post)
    obs.save(f"post_attn_{i}", x)
    pre, res, post, _ = cap.mhc.pre_sg(obs, layer.ffn_hc, x, "ffn", i)
    norm = layer.post_attention_layernorm(pre)
    obs.save(f"ffn_norm_{i}", norm)
    # This is a separate, full-prefix NextN call. ModelRunner's enclosing
    # ForwardContext still describes the last step of the target (often
    # a single decoded token). Let native TopK mask only the NextN tail.
    from dataclasses import replace
    from sglang.srt.model_executor.forward_context import get_forward_context, forward_context
    parent = get_forward_context()
    prior = parent.moe_num_token_non_padded() if parent.moe_num_token_non_padded else None
    valid = max(0, min(size, count - lane * size))
    if prior is not None:
        require(prior.numel() == 1, "unexpected target MoE bound")
        bound = torch.full_like(prior, valid)
    else:
        bound = torch.tensor([valid], dtype=torch.int32, device=norm.device)
    nested = replace(parent, moe_num_token_non_padded=lambda: bound, moe_dp_real_rows=lambda: None)
    with forward_context(nested):
        output = feed_forward(layer.mlp, norm, local_ids, ep, lane, obs, i, ENVELOPE)
    require(get_forward_context() is parent, "NextN did not restore target context")
    observed = obs.data[f"raw_scores_{i}"]
    require(observed.shape == (size, 8) and np.all(observed[:valid] > 0)
            and not np.any(observed[valid:]), ("NextN raw TopK mask", lane, count, valid))
    bound_proof = dict(target_bound=int(prior.item()) if prior is not None else None,
                       nextn_bound=valid, lane=lane, local_rows=size, active=count,
                       raw_sha256=array_hash(observed), native_padding_zero=True)
    obs.save(f"ffn_{i}", output)
    x = cap.mhc.post_sg(obs, output, x, res, post)
    obs.save(f"layer_{i}", x)
    norm = model.shared_head.norm(layer.hc_head(x.reshape(size, MULT, H)))
    obs.save("mtp_final_layernorm", norm)
    processor = cap.draft.logits_processor
    local = processor._compute_lm_head
    parts = []

    def observe_local(*args, **kwargs):
        shard = local(*args, **kwargs)
        parts.append(shard.detach().float().clone())
        return shard

    processor._compute_lm_head = observe_local
    try:
        logits = processor._get_logits(
            _ag(norm, group), cap.draft.lm_head,
            LogitsMetadata(forward_mode=ForwardMode.EXTEND), use_logits_buffer=False)[:count].float()
    finally:
        processor._compute_lm_head = local
    require(len(parts) == 1 and parts[0].shape == (ENVELOPE, V//TP)
            and logits.shape == (count, V) and bool(torch.isfinite(logits).all()), "NextN projection")
    scores = logits.log_softmax(-1)
    target = torch.tensor(base["labels"][1:], dtype=torch.long, device=logits.device)
    lp = scores[:-1].gather(1, target[:, None]).reshape(-1).cpu().numpy().copy()
    greedy = scores.max(dim=-1).values.cpu().numpy().copy()
    full, part = logits.cpu().numpy(), parts[0][:count].cpu().numpy()
    require(np.isfinite(lp).all() and np.isfinite(greedy).all() and len(lp) == count-1
            and array_hash(part) == array_hash(full[:, lane*(V//TP):(lane+1)*(V//TP)]),
            "NextN scores or vocabulary shards")
    obs.data.update(mtp_local_logits=part, mtp_target_logprob=lp, mtp_greedy_logprob=greedy)
    details = dict(
        job=cap.config["job"], rank=cap.rank, layer=i, mode=cap.draft_info["mode"],
        target_offset=2, count=count, valid_labels=count-1, valid_replies=int(base["reply_mask"][1:].sum()),
        nonfinite=0, project=obs.project, comm=obs.comm, mhc=cap.mhc.finish(before, [i]),
        router_bound=bound_proof,
        logits=array_hash(full), local_logits=array_hash(part), logprob=array_hash(lp),
        greedy_logprob=array_hash(greedy), target_norm=array_hash(hidden[:count].float().cpu().numpy()))
    path = cap.path/"mtp"
    with (path/f"{cap.key}.npz").open("xb") as f:
        np.savez(f, **obs.data)
    if lane == 0:
        with (cap.root/f"{cap.key}.mtp.npz").open("xb") as f:
            np.savez(f, tokens=base["tokens"], shifted_tokens=base["tokens"][1:],
                     positions=base["positions"][:-1], labels=base["labels"][1:],
                     label_mask=base["label_mask"][1:], reply_mask=base["reply_mask"][1:],
                     causal_mask=base["causal_mask"][:-1, :-1], logits=full, target_logprob=lp)
    write(path/f"{cap.key}.json", details)
