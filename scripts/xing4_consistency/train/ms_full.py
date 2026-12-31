"""MindFormers PyNative forward worker. Run under msrun on all participating nodes."""
import argparse
import json
import os
from pathlib import Path
import time

from mindspore import mint

from x4_layout import (
    TP, ENVELOPE, require, members, digest, read, write, load_cases, REDUCED_MANIFEST,
)
from x4_mesh import setup, validate_traffic


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pp", type=int, choices=(2, 4, 8), default=8)
    p.add_argument("--logical-pp", type=int, choices=(2, 4, 8))
    p.add_argument("--stage-offset", type=int, default=0)
    p.add_argument("--expected-node", type=int)
    p.add_argument("--reduced", action="store_true")
    p.add_argument("--mesh-only", action="store_true")
    p.add_argument("--model", type=Path)
    p.add_argument("--cases", type=Path)
    p.add_argument("--manifest-sha256")
    p.add_argument("--mtp", action="store_true", help="also execute the checkpoint's native MTP branch")
    p.add_argument("--native-loss", action="store_true",
                   help="execute native training loss and observe its immediate pre-loss logits")
    # Some msrun builds append local rank launcher arguments.
    p.add_argument("--local_rank", "--local-rank", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    base = members(0, args.pp, args.stage_offset, args.reduced, args.logical_pp)
    args.logical_pp = base["pp"]
    args.out = args.out.resolve()
    if not args.mesh_only:
        require(args.model and args.cases, "--model and --cases are required")
        require(not args.out.is_relative_to(args.model.resolve()), "write outside checkpoint")
        if args.reduced and not args.manifest_sha256:
            args.manifest_sha256 = REDUCED_MANIFEST
        require(args.manifest_sha256, "pin the SHA256 of the verified weight.sha256")
        require(os.environ.get("X4_MHC_MODE") == "vendor", "native CMHC is mandatory")
    return args


def _new(path, data):
    with path.open("xb") as out:
        out.write(data)


def prepare(args, info):
    """Use an identical immutable input file for every worker and every wave."""
    root = args.out
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not (root / "status.txt").exists(), "already complete, use another run directory")
    src = Path(__file__).resolve().parent
    files = [src/"ms_full.py", *sorted(src.glob("x4_*.py"))]
    job = dict(side="MS", mesh_only=args.mesh_only, reduced=args.reduced,
               partition=info["partition"], requested_mtp=args.mtp, native_loss=args.native_loss,
               manifest=args.manifest_sha256, envelope=ENVELOPE,
               script_hashes={p.name: digest(p.read_bytes()) for p in files})
    blob = None
    if not args.mesh_only:
        blob = args.cases.read_bytes()
        job["input_sha256"] = digest(blob)
    if info["physical_rank"] == 0:
        if args.stage_offset == 0:
            _new(root / "ms_job.json", (json.dumps(job, sort_keys=True, indent=2)+"\n").encode())
            if blob is not None:
                _new(root / "trajectory.json", blob)
            _new(root / "flags.txt", (
                f"--pp {args.pp} --logical-pp {args.logical_pp} " +
                ("--mesh-only" if args.mesh_only else "--observe-mc2 --envelope 192 --tile-six --slot-proof") +
                (" --reduced" if args.reduced else "") + (" --mtp" if args.mtp else "") +
                (" --native-loss" if args.native_loss else "") + "\n").encode())
        else:
            prev = read(root / f"rank{args.stage_offset*TP-1}" / "topology.json")
            stamp = read(root / f"segment_{prev['stage_offset']}.json")
            require(stamp["side"] == "MS" and stamp["stop"] == args.stage_offset and
                    stamp["complete"] and not args.mesh_only, "preceding MS segment incomplete")
    mint.distributed.barrier()
    require(read(root / "ms_job.json") == job, "worker or segment disagrees with frozen job")
    info.update(side="MS", job_sha256=digest((root/"ms_job.json").read_bytes()),
                input_sha256=job.get("input_sha256"))
    dst = root / f"rank{info['rank']}"
    dst.mkdir(mode=0o700)
    if blob is not None:
        require((root / "trajectory.json").read_bytes() == blob, "changed trajectory")
    return dst


def commit(args, info):
    """Record only completed waves. Require every worker before publishing status."""
    mint.distributed.barrier()
    if info["physical_rank"] == 0:
        start, stop = args.stage_offset, args.stage_offset + args.pp
        roots = [args.out / f"rank{r}" for r in range(start*TP, stop*TP)]
        ids, devices, hashes = set(), set(), {}
        for physical, root in enumerate(roots):
            path = root / "topology.json"
            row = read(path)
            require(row["complete"] and row["physical_rank"] == physical and
                    row["rank"] == start*TP + physical and row["job_sha256"] == info["job_sha256"],
                    ("incomplete worker", root))
            ids.add((row["hostname"], row["pid"]))
            devices.add((row["hostname"], row["device"]))
            hashes[root.name] = digest(path.read_bytes())
        require(len(ids) == len(devices) == len(roots), "duplicate worker or device")
        stamp = dict(side="MS", start=start, stop=stop, physical_pp=args.pp,
                     logical_pp=info["pp"], ranks=hashes, mesh_only=args.mesh_only,
                     complete=True, production_accepted=False)
        write(args.out / f"segment_{start}.json", stamp)
        if stop == info["pp"] and not args.mesh_only:
            require(len(list(args.out.glob("rank*/topology.json"))) == info["world"], "missing stage")
            _new(args.out / "status.txt", b"complete\n")
        if args.mesh_only:
            _new(args.out / "mesh_status.txt", b"complete\n")
    mint.distributed.barrier()


def main():
    args = arguments()
    started = time.monotonic()
    info, mesh = setup(args)
    dst = prepare(args, info)
    validate_traffic(info, mesh)
    write(dst / "mesh.json", info)
    if not args.mesh_only:
        from x4_forward import run
        run(args, info, mesh, dst, load_cases(args.out / "trajectory.json"))
    info.update(complete=True, mesh_only=args.mesh_only, elapsed_s=time.monotonic()-started)
    write(dst / "topology.json", info)
    commit(args, info)
    print("COMPLETE", info["rank"], info["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
