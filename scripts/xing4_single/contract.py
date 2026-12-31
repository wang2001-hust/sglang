"""Frozen comparison inputs. No source of logits or routing is accepted."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

WORLD, TP, PP, EP, CP = 8, 4, 2, 4, 1
V, H, E, K, LAYERS, MULT = 131072, 7168, 384, 8, 8, 4
MANIFEST = "dad174725d4a35e506dd9ee1e03a2abaa326a3dcdd5daa43f8e3696285b668b0"
CONFIG = "29bd8f8735d1e4cdb407d130b743647bb2c4e15c2f50a000fb06e7bdc7b1928e"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def array_hash(arr):
    return digest(np.ascontiguousarray(arr))


def verify(model):
    if digest((model / "weight.sha256").read_bytes()) != MANIFEST:
        raise ValueError("Unexpected checkpoint shard list")
    if digest((model / "config.json").read_bytes()) != CONFIG:
        raise ValueError("Unexpected HF config")
    cfg = read(model / "config.json")
    for key, value in dict(num_hidden_layers=LAYERS, n_routed_experts=E,
                           num_experts_per_tok=K, vocab_size=V, hidden_size=H,
                           num_hash_layers=3, hc_mult=MULT).items():
        if cfg[key] != value:
            raise ValueError((key, cfg[key]))
    return cfg


def trajectory(case):
    seq = case["tokens"] + case["decode"]
    if (len(case["tokens"]) < 2 or len(seq) > 256
            or any(type(t) is not int or not 0 <= t < V for t in seq)):
        raise ValueError("outside probe envelope")
    return np.array(seq, dtype=np.int32)


def load_cases(path):
    cases = read(path)
    if not cases:
        raise ValueError("empty trajectory")
    for key, case in cases.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or set(case) != {"tokens","decode"}:
            raise ValueError(key)
        trajectory(case)
    return cases


def labels(case):
    ids = trajectory(case)
    n = len(ids)
    prompt = len(case["tokens"])
    return dict(tokens=ids, positions=np.arange(n, dtype=np.int32),
                labels=ids[1:], label_mask=np.ones(n-1, dtype=np.uint8),
                reply_mask=(np.arange(1, n) >= prompt).astype(np.uint8),
                causal_mask=np.triu(np.ones((n, n), dtype=np.uint8), k=1))


def envelope(n, fixed=0):
    """Single-user request length contract. Static mode is independent of budget."""
    if not 1 <= n <= 256 or type(fixed) is not int:
        raise ValueError(("invalid extent", n, fixed))
    if fixed == 0:
        return ((n + TP - 1)//TP)*TP
    if not n <= fixed <= 256 or fixed % TP:
        raise ValueError(("outside fixed envelope", n, fixed))
    return fixed


def fsdp_members(rank):
    if not 0<=rank<WORLD:
        raise ValueError(rank)
    info = dual_members(rank)
    lane = info["lane"]
    info.update(ep=TP,efsdp=2,sparse=info["dense"].copy(),
                fsdp_ranks=[lane,lane+TP],experts=[lane*E//TP,(lane+1)*E//TP])
    return info


def replica_members(rank):
    if not 0<=rank<TP:
        raise ValueError(rank)
    info = fsdp_members(rank)
    del info["fsdp_ranks"]
    info.update(world=TP,dp=1,efsdp=1)
    return info


def dual_members(rank):
    """One stage with two attention-DP groups and a single physical EP8."""
    dp, lane = divmod(rank, TP)
    return dict(world=WORLD, rank=rank, stage=0, lane=lane, tp=TP, ep=WORLD,
                pp=1, cp=1, sp=True, dp=2, etp=1, efsdp=1, data_lane=dp,
                dense=list(range(dp*TP,(dp+1)*TP)), sparse=list(range(WORLD)),
                pipeline=[rank], layers=list(range(LAYERS)),
                experts=[rank*(E//WORLD),(rank+1)*(E//WORLD)])


def paired_cases(path):
    cases = list(load_cases(path).items())
    if len(cases)%2:
        raise ValueError("two distinct prompts per dispatch required")
    for j in range(0, len(cases), 2):
        a,b = cases[j:j+2]
        if (a[1]["decode"] or b[1]["decode"] or a[1]==b[1]
                or len(a[1]["tokens"])!=len(b[1]["tokens"]) or len(a[1]["tokens"])%TP):
            raise ValueError(("invalid DP pair",a,b))
        yield a,b


def pipeline_members(rank):
    """Actual PP8 control, all 384 experts on each stage, no TP or EP."""
    if not 0 <= rank < WORLD:
        raise ValueError(rank)
    return dict(world=WORLD, rank=rank, stage=rank, lane=0, tp=1, ep=1,
                pp=WORLD, cp=1, sp=False, dp=1, etp=1, efsdp=1,
                dense=[rank], sparse=[rank], pipeline=list(range(WORLD)),
                layers=[rank], experts=[0,E])


def members(rank):
    stage, lane = divmod(rank, TP)
    return dict(world=WORLD, rank=rank, stage=stage, lane=lane, tp=TP, ep=EP,
                pp=PP, cp=CP, sp=True, dp=1, etp=1, efsdp=1,
                dense=list(range(stage * TP, (stage + 1) * TP)),
                sparse=list(range(stage * TP, (stage + 1) * TP)),
                pipeline=list(range(lane, WORLD, TP)),
                layers=list(range(stage * 4, (stage + 1) * 4)),
                experts=[lane * (E // EP), (lane + 1) * (E // EP)])


def as_rows(value, rows, integer=False):
    x = np.asarray(value, dtype=np.int32 if integer else np.float32).reshape(rows, -1).copy()
    if not np.isfinite(x).all():
        raise FloatingPointError("nonfinite boundary")
    return x
