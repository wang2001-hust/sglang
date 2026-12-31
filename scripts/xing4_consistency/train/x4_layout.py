"""Shared, accelerator-independent geometry for the BF16 Xing4 probes.

Only the full 61+1 and the separately identified 8+1 fixtures are accepted.
Contiguous stages are the common denominator of the two engine implementations.
When stages are run in waves, logical and physical coordinates stay distinct.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


TP = EP = 4
CP = 1
V, H, F, E, K, MULT = 131072, 7168, 2048, 384, 8, 4
ENVELOPE = 192
FULL = (7, 8, 8, 8, 8, 8, 8, 6)
REDUCED = (4, 4)
FULL_CONFIG = "f7ccb155ab4b70ca93308b6c750f4a971eaaf037d03f79a4a49fc05a2a196a85"
FULL_INDEX = "dabc993ce8c91905e31ccebc4fb3730c966099cf851d933f516c8be4a6491a16"
REDUCED_CONFIG = "29bd8f8735d1e4cdb407d130b743647bb2c4e15c2f50a000fb06e7bdc7b1928e"
REDUCED_MANIFEST = "dad174725d4a35e506dd9ee1e03a2abaa326a3dcdd5daa43f8e3696285b668b0"


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def decode(data):
    def unique(pairs):
        result = {}
        for key, val in pairs:
            require(key not in result, ("duplicate JSON key", key))
            result[key] = val
        return result
    return json.loads(data, object_pairs_hook=unique)


def read(path):
    return decode(Path(path).read_bytes())


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(arr):
    return digest(np.ascontiguousarray(arr))


def trajectory(case):
    require(set(case) == {"tokens", "decode"} and
            all(isinstance(v, list) for v in case.values()), "trajectory fields")
    seq = case["tokens"] + case["decode"]
    require(2 <= len(case["tokens"]) <= len(seq) <= ENVELOPE and
            all(type(t) is int and 0 <= t < V for t in seq), "trajectory bounds")
    return np.array(seq, dtype=np.int32)


def load_cases(path):
    cases = read(path)
    require(isinstance(cases, dict) and len(cases) > 0, "empty trajectory")
    for name, case in cases.items():
        require(re.fullmatch(r"[A-Za-z0-9_-]+", name), ("case", name))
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


def members(physical_rank, pp=8, stage_offset=0, reduced=False, logical_pp=None):
    logical_pp = logical_pp if logical_pp is not None else (pp if reduced else 8)
    require((logical_pp in (2, 4, 8) if reduced else logical_pp == 8), "logical PP")
    partition = (8 // logical_pp,) * logical_pp if reduced else FULL
    logical_pp = len(partition)
    require(pp in (2, 4, 8) and 0 <= physical_rank < TP*pp and
            stage_offset >= 0 and stage_offset + pp <= logical_pp,
            ("unsupported stage range", physical_rank, pp, stage_offset))
    rank = physical_rank + TP*stage_offset
    stage, lane = divmod(rank, TP)
    start = sum(partition[:stage])
    return dict(
        world=logical_pp * TP, rank=rank, stage=stage, lane=lane,
        tp=TP, ep=EP, pp=logical_pp, cp=CP, sp=True, dp=1, etp=1, efsdp=1,
        dense=list(range(stage*TP, (stage+1)*TP)),
        sparse=list(range(stage*TP, (stage+1)*TP)),
        pipeline=list(range(lane, logical_pp*TP, TP)),
        layers=list(range(start, start+partition[stage])),
        experts=[lane*(E//EP), (lane+1)*(E//EP)],
        physical_world=pp*TP, physical_rank=physical_rank, physical_stage=stage-stage_offset,
        physical_pp=pp, stage_offset=stage_offset, segmented=pp != logical_pp,
        reduced=reduced, partition=list(partition), production_accepted=False,
    )


def physical_groups(info):
    stage = info["physical_stage"]
    tp = list(range(stage*TP, (stage+1)*TP))
    return dict(tp=tp, ep=list(tp), pp=list(range(info["lane"], info["physical_world"], TP)))


def mesh_pattern(lane, shape):
    """Leave seven stage offsets and the TP lane tag exactly representable in BF16."""
    require(0 <= lane < TP, "bad TP lane")
    return (np.arange(np.prod(shape), dtype=np.int32) % 57 + lane*64).reshape(shape)
