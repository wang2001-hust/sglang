"""Contracts for the single-host, eight-stage time-multiplexed prefill.

A physical attention group evaluates eight independent sequences. Eight x
two x four SP lanes give 64 logical sender lanes. Every EP8 owner processes
eight blocks of six experts. Physical PP size is one. Adjacent logical stages
run on opposite TP4 groups. Only dense states and live activations cross the
point-to-point boundaries. No reference outputs are inputs.
"""
import numpy as np
from contract import TP, WORLD, H, E, K, LAYERS, V, load_cases, labels, array_hash

BATCH, LENGTH = 8, 64
S = LENGTH//TP
LOCAL_ROWS = S*BATCH
GROUP_ROWS = LENGTH*BATCH
FULL_BATCH = BATCH*2
OWNER = 6


def waves(path, pilot=False):
    cases = load_cases(path)
    names = [f"V{i:02d}" for i in range(2*FULL_BATCH)]
    token_set = {tuple(cases[k]["tokens"]) for k in names}
    if (len(token_set)!=2*FULL_BATCH or any(len(t)!=LENGTH for t in token_set)
            or any(cases[k]["decode"] for k in names) or list(cases)!=names):
        raise ValueError("require the 32 frozen distinct 64-token inputs")
    a,b = names[:FULL_BATCH], names[FULL_BATCH:]
    groups = [a] if pilot else [a, a, b, a[::-1]]
    for i, group in enumerate(groups):
        yield f"W{i}", {k:cases[k] for k in group}


def tensors(cases, batch):
    if len(set(batch))!=BATCH or not set(batch)<=set(cases):
        raise ValueError("wrong active requests")
    items = [labels(cases[k]) for k in batch]
    return {key:np.stack([x[key] for x in items]) for key in items[0]}


def coordinates(rank, layer):
    # The dense state changes physical group on every edge. FFN is mapped
    # back onto the same EP8 senders on every layer, including its input IDs.
    return dict(dense_group=rank//TP ^ (layer%2), ffn_group=rank//TP,
                tp_lane=rank%TP, physical_peer=rank^TP,
                expert_range=[rank*E//WORLD,(rank+1)*E//WORLD])


def payload(x):
    y = x.to_local() if hasattr(x,"to_local") else x
    if hasattr(y, "asnumpy"):
        import mindspore as ms
        return y.astype(ms.float32).asnumpy().reshape(-1,y.shape[-1]).copy()
    return y.detach().float().cpu().numpy().reshape(-1,y.shape[-1]).copy()


def hop(book, tag, before, after):
    if tag in book or before.shape!=after.shape or before.dtype!=after.dtype:
        raise ValueError(("duplicate or malformed handoff",tag))
    a, b = payload(before), payload(after)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise FloatingPointError(tag)
    book[tag] = dict(send=array_hash(a),received=array_hash(b),
                     shape=list(a.shape),dtype=str(before.dtype))


def boundaries():
    for i in range(LAYERS):
        if i%2:
            yield f"to_ffn_{i}"
            yield f"from_ffn_{i}"
        yield f"pp_{i}" if i+1<LAYERS else "to_head"


def annotate(meta,rank):
    meta.update(physical=dict(tp=4,pp=1,ep=8,cp=1,sp=True,efsdp=1,dp=2),
                stages=[coordinates(rank,i) for i in range(LAYERS)],
                logical=dict(stages=LAYERS,expert_groups=E//OWNER,dp=FULL_BATCH),
                production_accepted=False)
    if list(meta["hops"])!=list(boundaries()):
        raise ValueError(("missing live exchange",list(meta["hops"])))
    return meta
