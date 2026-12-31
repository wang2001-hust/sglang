"""Admit native PreCmhc only after the actual seven MS output layouts are known."""
import json
import os
from pathlib import Path
import platform
import re
from check_vendor import require, sha, selection

SIZES = (*range(1, 49), 64, 96, 128, 192, 256)
EPS = 1e-6
ROLES = ("hin", "hpost", "hres", "inv_rms", "h_mix", "h_pre", "coeff")
TAILS = ((7168,), (4,), (16,), (), (32,), (4,), (24,))


def toolkit(home):
    """Reject aliases to other toolkit versions, even when the shell path looks valid."""
    root = Path("/usr/local/Ascend/cann-9.2.2")
    home = Path(home).resolve(strict=True)
    require(home == root.resolve(strict=True) and home.name == "cann-9.2.2",
            ("source /usr/local/Ascend/cann-9.2.2/set_env.sh", str(home)))
    require(platform.machine() == "aarch64", "requires native AArch64 CANN")
    files = ["set_env.sh", "include/aclnn/acl_meta.h", "include/aclnnop/aclnn_mhc_post.h"]
    paths = {n: str((home / "lib64" / n).resolve(strict=True))
             for n in ("libopapi.so", "libnnopbase.so")}
    require(all(Path(p).is_relative_to(home) for p in paths.values()), "aliased CANN libraries")
    return dict(home=str(home), machine=platform.machine(), libraries=paths,
                headers_env={name: sha(home / name) for name in files})


def layouts(n):
    require(n in SIZES, "unmeasured SP row count")
    return [{"name": k, "dtype": "bf16" if j == 0 else "fp32", "shape": [n, 1, *tail]}
            for j, (k,tail) in enumerate(zip(ROLES, TAILS, strict=True))]


def identity(meta):
    require(meta["post_only"] is False, "post-only library cannot launch PreCmhc")
    where = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    profile = toolkit(where)
    require(profile == meta["profile"], "toolkit changed after bridge build")
    vendor, library = selection(os.environ)
    pin = os.environ["X4_CMHC_PIN"]
    require(str(where) == meta["cann"] and where.name == "cann-9.2.2" and
            str(vendor) == meta["vendor"]["vendor"] and str(library) == meta["vendor"]["file"]
            and pin == sha(library) == meta["vendor"]["sha256"], "wrong library for preflight")
    return dict(vendor=pin, bridge=meta["bridge"], cann=str(where), profile=profile, eps=[EPS,EPS],
                mode="npu_mhc_pre_cmhc", gamma_input=None,
                contract=sha(Path(__file__)), bridge_py=sha(Path(__file__).with_name("torch_bridge.py")))


def validate(record, stamp, *, paired):
    require(record["identity"] == stamp and record["stage"] == ("paired" if paired else "ms")
            and record["measured"] is True and record["vendor_mapped"] is True, "preflight provenance")
    require(set(record["layouts"]) == {str(n) for n in SIZES}, "incomplete preflight")
    require(all(record["layouts"][str(n)] == layouts(n) for n in SIZES),
            "PreCmhc output layout differs from the installed MS binding")
    count = len(SIZES)*2*2  # two permutation blends, two executions each
    require(record["ms_calls"] == count and record["same_side_ms"] is True,
            "missing repeated MS evaluations")
    if paired:
        require(record["sg_calls"] == count and record["same_side_sg"] is True and
                record["mismatched_outputs"] == 0 and record["passed"] is True and
                record["paired_outputs"] == len(ROLES)*len(SIZES)*2,
                "unverified seven-output parity")
    require(record["model_verified"] is False, "operator test cannot certify a model")
    return True


def gate(meta, *, paired=True):
    # The layout certificate contains no input tensors, scores or expected outputs.
    proof = Path(os.environ["X4_CMHC_PROOF"]).resolve(strict=True)
    pin = os.environ["X4_CMHC_PROOF_SHA"]
    require(re.fullmatch(r"[a-f0-9]{64}", pin) and sha(proof)==pin, "preflight checksum")
    raw = json.loads(proof.read_bytes())
    validate(raw, identity(meta), paired=paired)
    return pin


if __name__ == "__main__":
    folder = Path(os.environ["X4_CMHC_BRIDGE"]).resolve(strict=True)
    meta = json.loads((folder/"bridge.json").read_bytes())
    require(sha(folder/"x4_bridge.so") == meta["bridge"] and
            meta["source"] == sha(Path(__file__).with_name("op_bridge.cc")), "bridge digest")
    print("PreCmhc proof", gate(meta))
