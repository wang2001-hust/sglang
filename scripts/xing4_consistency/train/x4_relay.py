"""MS-only bridge for nonresident PP wave diagnostics.

A wave boundary includes only the original BF16 residual. It may never
substitute scores, router decisions or hidden states from another framework.
"""
from pathlib import Path

import numpy as np

from x4_layout import TP, H, MULT, ENVELOPE, require, array_hash, digest, read, write


SHAPE = (ENVELOPE//TP, 1, MULT*H)


def descriptor(info, src, name):
    return dict(side="MS", role="prior_wave_bf16_residual", job_sha256=info["job_sha256"],
                manifest=info["manifest"], config=info["config"], case=name,
                input_sha256=info["input_sha256"], src=src, dst=src+TP,
                shape=list(SHAPE), dtype="BF16", physical_pp_link=False)


def store(root, info, name, host):
    require(info["physical_stage"] == info["physical_pp"]-1 and info["stage"] < info["pp"]-1,
            "expected MS wave tail")
    require(host.shape == (SHAPE[0], SHAPE[-1]) and host.dtype == np.float32 and
            np.isfinite(host).all() and not (host.view("<u4") & 0xffff).any(), "bad outgoing BF16")
    stem = Path(root) / f"rank{info['rank']}" / f"{name}.msres"
    raw = (host.reshape(SHAPE).view("<u4") >> 16).astype("<u2")
    with Path(str(stem) + ".u16").open("xb") as out:
        out.write(np.ascontiguousarray(raw))
    meta = descriptor(info, info["rank"], name)
    meta.update(raw_sha256=array_hash(raw), expanded_sha256=array_hash(host))
    write(str(stem)+".json", meta)
    return meta


def load(root, info, name):
    require(info["physical_stage"] == 0 and info["stage"] > 0, "expected MS wave start")
    src = info["rank"] - TP
    stem = Path(root) / f"rank{src}" / f"{name}.msres"
    meta = read(str(stem)+".json")
    raw = np.fromfile(str(stem)+".u16", dtype="<u2").reshape(SHAPE)
    state = (raw.astype("<u4") << 16).view("<f4")
    expect = descriptor(info, src, name)
    expect.update(raw_sha256=array_hash(raw), expanded_sha256=array_hash(state))
    require(np.isfinite(state).all() and meta == expect, ("MS residual provenance", src, name))
    # This wave receives the raw residual. Read only the prior provenance
    # metadata here. None of the preceding worker's NPZ evidence is loaded.
    receipt_path = Path(root) / f"rank{src}" / "topology.json"
    receipt = read(receipt_path)
    stamp = read(Path(root) / f"segment_{receipt['stage_offset']}.json")
    require(receipt["side"] == stamp["side"] == "MS" and receipt["complete"] and
            stamp["complete"] and stamp["stop"] == info["stage"] and
            stamp["ranks"][f"rank{src}"] == digest(receipt_path.read_bytes()) and
            receipt["cases"][name]["outgoing"] == meta, ("MS segment evidence", src, name))
    return state, meta
