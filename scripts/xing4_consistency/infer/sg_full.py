"""Multi-node SGLang Engine probe. Every node runs this same entrypoint."""
from __future__ import annotations

import inspect
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))

from x4_layout import (
    ENVELOPE, TP, digest, labels, load_cases, read, require, trajectory, write,
)
from x4_weights import FullBank
from x4_sg_contract import (
    BASE, ENV, arguments, check_cases, check_sampled_inputs, check_steps, options, set_runtime, signature, wait,
)


def frozen_sources(repo):
    import cmhc_hooks
    from x4_layout import members
    from x4_weights import FullBank
    hooks = Path(cmhc_hooks.__file__).resolve().parent
    base = repo/"python/sglang/srt"
    src = [Path(__file__), *sorted(HERE.glob("x4_sg_*.py")), Path(inspect.getfile(members)),
           Path(inspect.getfile(FullBank))]
    src.extend(hooks/name for name in ("cmhc_hooks.py", "pre_contract.py", "torch_bridge.py",
                                       "check_vendor.py", "op_bridge.cc"))
    src.extend(repo/"scripts/xing4_single"/name for name in (
        "slot_proof.py", "chain_common.py", "contract.py", "analyze.py"))
    src.extend(base/name for name in (
        "entrypoints/engine.py", "models/telechat_v4.py", "models/xing4_0.py", "models/deepseek_v2.py",
        "configs/telechat_v4.py", "models/deepseek_nextn.py", "layers/logits_processor.py",
        "layers/sampler.py", "managers/scheduler_components/logprob_result_processor.py",
        "runtime_context.py", "distributed/bootstrap.py", "distributed/parallel_state.py",
        "distributed/utils.py", "weight_cache/protocol.py", "hardware_backend/npu/attention/mla_cache.py",
        "models/deepseek_common/deepseek_weight_loader.py", "managers/scheduler_pp_mixin.py",
        "model_loader/telechat_weights.py", "model_loader/loader.py", "layers/layernorm_sp.py"))
    src.extend(sorted((base/"layers").glob("telechat*.py")))
    require((base/"layers/telechat_single.py").is_file(), "missing TeleChat SP kernel adaptation")
    return {str(path): digest(path.read_bytes()) for path in src}


def require_base(repo):
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                   timeout=10, text=True).strip()
    require(head == BASE, ("wrong SGLang base", head))
    require(os.environ.get("X4_MHC_MODE") == "vendor", "activate the verified PreCmhc bridge")
    require(Path(os.environ["ASCEND_HOME_PATH"]).resolve() == Path("/usr/local/Ascend/cann-9.2.2"),
            "must use the actual CANN 9.2.2 toolkit")


def new(path, blob):
    with path.open("xb") as f:
        f.write(blob)


def prepare(args, info, cfg, opts, cases, raw, sources, mhc):
    root, offset, node = args.out, args.stage_offset, args.node_rank
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not (root/"status.txt").exists() and not (root/"pilot_status.txt").exists(),
            "previously completed run")
    claim = root/f"node{node}.segment_{offset}.json"
    require(not claim.exists(), ("use a new output path", claim))
    write(claim, dict(node_rank=node, hostname=socket.gethostname(), pid=os.getpid(), job=cfg["job"],
                      options=opts, physical_partition=cfg["physical_partition"], code=sources, mhc=mhc,
                      visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"], input_sha256=cfg["input_sha256"]))
    if node == 0:
        if offset == 0:
            new(root/"head.txt", (BASE+"\n").encode())
            new(root/"trajectory.json", raw)
            new(root/"flags.txt", ("--mc2 --reserve --gate-shape --shared-shape --tile-six "
                                   "--k-major --slot-proof --envelope 192 "
                                   f"--chunk {args.chunk} --pp {args.pp}\n").encode())
            write(root/"run.json", dict(
                side="SG", job=cfg["job"], mhc=mhc, options=opts, cases=cases, config=cfg["metadata"]["config"],
                manifest=cfg["manifest"], metadata=cfg["metadata"], input_sha256=cfg["input_sha256"],
                partition=info["partition"], segmented=info["segmented"], reduced=args.reduced,
                physical_pp=args.pp, logical_pp=args.logical_pp, chunk=args.chunk, pilot=args.pilot,
                tile_six=True, reserve=True, gate_shape=True, shared_shape=True, mc2=True,
                envelope=ENVELOPE, k_major=True, slot_proof=True, shared_expert_tp=1,
                dispatcher="AscendOpsDispatcher._alltoall_single", mtp=args.mtp, production_accepted=False))
        else:
            previous = read(root/f"segment_{offset-args.pp}.json")
            require(previous["side"] == "SG" and previous["complete"] and previous["stop"] == offset
                    and previous["job"] == cfg["job"], "missing preceding SG segment")
    paths = [root/f"node{r}.segment_{offset}.json" for r in range(args.nnodes)]
    wait(root, [root/"run.json", *paths], cfg["deadline"], offset)
    require(read(root/"run.json")["job"] == cfg["job"] and (root/"trajectory.json").read_bytes() == raw,
            "run identity, source or inputs changed")
    all_nodes = [read(p) for p in paths]
    require(len(set(n["hostname"] for n in all_nodes)) == args.nnodes, "duplicate engine hosts")
    for index, entry in enumerate(all_nodes):
        require(entry["node_rank"] == index and entry["job"] == cfg["job"]
                and entry["physical_partition"] == cfg["physical_partition"]
                and entry["options"] == dict(opts, node_rank=index, model_path=entry["options"]["model_path"]),
                ("peer configuration mismatch", index))


def verify_capture(args, cfg, key, case, response):
    root, offset = args.out, args.stage_offset
    n = len(trajectory(case))
    ranks = [root/f"rank{r}" for r in range(offset*TP, (offset+args.pp)*TP)]
    expected = []
    for rank in ranks:
        start = 0
        while start < len(case["tokens"]):
            expected.append(rank/f"{key}.{start:04d}.json")
            start += args.chunk if args.chunk > 0 else n
        expected.extend(rank/f"{key}.{j:04d}.json" for j in range(len(case["tokens"]), n))
    wait(root, expected, min(time.monotonic()+180, cfg["deadline"]), offset)
    sampled = response["output_ids"]
    require(len(sampled) == len(case["decode"])+1, "short engine response")
    if key.startswith("NAT_") and not args.pilot:
        require(case["decode"] == sampled[:-1], ("unforced tokens changed", key))
    histories, phases = {}, None
    for rank in ranks:
        files = sorted(rank.glob(f"{key}.*.json"))
        steps = [read(path) for path in files]
        path = check_steps(steps, case, args.chunk)
        check_sampled_inputs(steps, case, sampled)
        require(phases is None or phases == path, ("inconsistent schedule", key, rank))
        phases = path
        r = int(rank.name[4:])
        require(all(step["job"] == cfg["job"] and step["rank"] == r and
                    step["pilot"] == args.pilot for step in steps), ("wrong rank step", rank))
        if args.pilot:
            require(sum([s["pilot_ids"] for s in steps], []) == case["tokens"]+sampled[:-1],
                    ("pilot prompt/history", key, r))
            if r >= (args.logical_pp-1)*TP:
                observed = [s["pilot_greedy_id"] for s in steps if s["stop"] >= len(case["tokens"])]
                require(observed == sampled, ("pilot greedy IDs do not match the full vocabulary", key, r))
        else:
            require(all(path.with_suffix(".npz").is_file() for path in files),
                    ("missing raw capture", key, rank))
            if args.mtp and r >= (args.logical_pp-1)*TP:
                draft = rank/"mtp"
                require((draft/f"{key}.npz").is_file()
                        and read(draft/f"{key}.json")["job"] == cfg["job"],
                        ("missing NextN capture", key, r))
                if r % TP == 0:
                    require((root/f"{key}.mtp.npz").is_file(), "missing NextN vocabulary")
            if r >= TP:
                earlier = histories.get(r-TP)
                if earlier is None:
                    earlier = [read(p) for p in sorted((root/f"rank{r-TP}").glob(f"{key}.*.json"))]
                require([s["pp_out"] for s in earlier] == [s["pp_in"] for s in steps],
                        ("PP handoff mismatch", key, r))
        histories[r] = steps
    return phases


def generate(engine, args, cfg, cases, *, pending=None):
    root, offset = args.out, args.stage_offset
    terminal = offset+args.pp == args.logical_pp
    pilots, captured = {}, {}
    for j, (name, case) in enumerate(cases.items()):
        require(time.monotonic() < cfg["deadline"], "SG controller timeout")
        print("SG_REQUEST", name, flush=True)
        write(root/f"issued_{offset}_{j}.json", dict(name=name, job=cfg["job"]))
        result = engine.generate(
            input_ids=[case["tokens"]], return_logprob=True, logprob_start_len=0,
            sampling_params=dict(temperature=0.0, max_new_tokens=len(case["decode"])+1, ignore_eos=True))
        require(not isinstance(result, list) or len(result) == 1, "expected one SG response")
        response = result[0] if isinstance(result, list) else result
        print("SG_RESPONSE", name, len(response["output_ids"]), flush=True)
        if pending is None:
            captured[name] = verify_capture(args, cfg, name, case, response)
        else:
            # Do not leave PP workers polling while the controller reads
            # hundreds of records from a shared file system. Validate the
            # original response after shutdown, strictly before commit.
            pending[name] = response
        if args.pilot:
            ids = response["output_ids"][:-1]
            pilots[f"NAT_{name}"] = dict(tokens=case["tokens"], decode=ids)
            pilots[f"NAT_{name}_full"] = dict(tokens=case["tokens"] + ids, decode=[])
            write(root/f"pilot_{name}.json", response)
        elif terminal:
            write(root/f"{name}.response.json", response)
            with (root/f"{name}.labels.npz").open("xb") as stream:
                np.savez(stream, **labels(case))
        # Intermediate wave responses never enter scoring or the next wave.
        if pending is None:
            print("SG_CAPTURE_OK", name, captured[name], flush=True)
    if args.pilot:
        write(root/"sampled.json", pilots)
    return captured


def commit(args, cfg, captured):
    offset, root = args.stage_offset, args.out
    terminal = offset+args.pp == args.logical_pp
    ids, devices, hashes = set(), set(), {}
    for r in range(offset*TP, (offset+args.pp)*TP):
        path = root/f"rank{r}"/"topology.json"
        row = read(path)
        require(row["rank"] == r and row["physical_rank"] == r-offset*TP and
                row["job"] == cfg["job"] and row["loaded"], ("incomplete SG rank", r))
        ids.add((row["hostname"], row["pid"]))
        devices.add((row["hostname"], row["device"]))
        hashes[path.parent.name] = digest(path.read_bytes())
    require(len(ids) == len(devices) == args.pp*TP, "duplicate workers or devices")
    write(root/f"segment_{offset}.json", dict(
        side="SG", start=offset, stop=offset+args.pp, job=cfg["job"], complete=True,
        physical_pp=args.pp, logical_pp=args.logical_pp, ranks=hashes, phases=captured,
        pilot=args.pilot, scheduler_only_head=not terminal, production_accepted=False))
    if terminal:
        require(len(list(root.glob("rank*/topology.json"))) == args.logical_pp*TP, "missing logical stages")
        new(root/("pilot_status.txt" if args.pilot else "status.txt"), b"complete\n")


def run(args, info, deadline):
    repo = Path(os.environ.get("X4_REPO", "/workspace/sglang")).resolve(strict=True)
    require_base(repo)
    import cmhc_hooks as mhc
    node, offset, root = args.node_rank, args.stage_offset, args.out
    bank = FullBank(args.model, args.manifest_sha256, args.reduced)
    opts, plan, shift = options(args, info, bank.cfg)
    set_runtime(plan)
    raw = args.cases.read_bytes()
    cases = load_cases(args.cases)
    check_cases(args, info, cases)
    require(args.cases.read_bytes() == raw, "trajectory changed")
    sources = frozen_sources(repo)
    job = signature(args, info, sources, digest(raw), bank.metadata)
    cfg = dict(model=str(args.model), manifest=args.manifest_sha256, root=str(args.out),
               job=job, input_sha256=digest(raw), metadata=bank.metadata,
               pp=args.pp, logical_pp=args.logical_pp, stage_offset=offset, shift=shift,
               physical_partition=plan, node_rank=node, nnodes=args.nnodes, pilot=args.pilot, mtp=args.mtp,
               deadline=deadline, gamma_layers=bank.cfg["cmhc_gamma_num_layers"],
               gamma=bank.cfg["cmhc_gamma"], mtp_share_parameters=bank.cfg.get("mtp_share_parameters"))
    prepare(args, info, cfg, opts, cases, raw, sources, mhc.identity())
    os.environ[ENV] = json.dumps(cfg)
    from x4_sg_capture import install
    import sglang as sgl
    require(Path(inspect.getfile(sgl)).resolve().is_relative_to(repo/"python"), "wrong SGLang import")
    hook = install()
    engine = None
    complete = root/f"scored_{offset}.json"
    captured, pending = {}, {}
    try:
        engine = sgl.Engine(**opts)
        write(root/f"ready_{offset}_{node}.json", dict(job=job, node_rank=node))
        if node == 0:
            wait(root, [root/f"ready_{offset}_{r}.json" for r in range(args.nnodes)], deadline, offset)
            generate(engine, args, cfg, cases, pending=pending)
            write(complete, dict(job=job, received=list(pending), validated=False))
        else:
            # SGLANG_BLOCK_NONZERO_RANK_CHILDREN=0 leaves the API control flow
            # on this node alive until the final writer reports completion.
            wait(root, [complete], deadline, offset)
            require(read(complete)["job"] == job, "leader identity changed")
        if args.nnodes > 1:
            # The follower discovers the publication through NFS. Wait for
            # every controller to confirm it before tearing down PP workers.
            from datetime import timedelta
            from torch.distributed import TCPStore
            host, port = args.dist_init_addr.rsplit(":", 1)
            remain = int(min(120, deadline - time.monotonic()))
            require(remain > 0, "no time for coordinated PP shutdown")
            fence = TCPStore(host, int(port)+130, args.nnodes, node == 0,
                             timeout=timedelta(seconds=remain))
            key = cfg["job"] + "-" + str(offset) + "-"
            fence.set(key+str(node), "scored")
            fence.wait([key+str(i) for i in range(args.nnodes)])
            print("SG_SHUTDOWN_READY",node,offset,flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if engine is not None:
            engine.shutdown()
        hook.remove()
    require(sources == frozen_sources(repo) and (root/"trajectory.json").read_bytes() == raw,
            "source files or frozen prompt changed during SG run")
    bank.validate_unchanged()
    write(root/f"shutdown_{offset}_{node}.json", dict(job=job, node_rank=node))
    if node == 0:
        wait(root, [root/f"shutdown_{offset}_{r}.json" for r in range(args.nnodes)], deadline, offset)
        from concurrent.futures import ThreadPoolExecutor
        require(list(cases)==list(pending), "incomplete controller response set")
        with ThreadPoolExecutor(max_workers=4) as pool:
            checks={name:pool.submit(verify_capture, args, cfg, name, case, pending[name])
                    for name,case in cases.items()}
            for name,check in checks.items():
                captured[name]=check.result()
                print("SG_CAPTURE_OK",name,captured[name],flush=True)
        commit(args, cfg, captured)
    print("SG_NODE_COMPLETE", node, offset, flush=True)


def main():
    os.umask(0o077)
    args, info = arguments()
    try:
        run(args, info, time.monotonic()+args.timeout_sec)
    except BaseException as exc:
        claim = args.out/f"node{args.node_rank}.segment_{args.stage_offset}.json"
        if claim.is_file() and read(claim).get("pid") == os.getpid():
            marker = args.out/f"failure_{args.stage_offset}_{args.node_rank}.json"
            if not any(path.exists() for path in (marker, args.out/"status.txt", args.out/"pilot_status.txt")):
                write(marker, dict(node=args.node_rank, error=type(exc).__name__))
        raise


if __name__ == "__mp_main__" and ENV in os.environ:
    from x4_sg_capture import install
    _worker = install()

if __name__ == "__main__":
    main()
