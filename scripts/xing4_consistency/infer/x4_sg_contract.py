"""Pure CPU admission checks, launch options and disk boundaries."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from x4_layout import (
    ENVELOPE, EP, H, MULT, TP, V, REDUCED_MANIFEST, array_hash, digest, members,
    read, require, trajectory, write,
)

BASE = "daa3228f13f496b54f5a7496f1fb54ef22443aa4"
ENV = "X4_SG_LAUNCH"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="Single-request, fixed-weight SGLang PP forward")
    for key in ("model", "cases", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--reduced", action="store_true", help="Separate 8+1 checkpoint only")
    parser.add_argument("--pp", type=int, default=8, choices=(2, 4, 8))
    parser.add_argument("--logical-pp", type=int, choices=(2, 4, 8))
    parser.add_argument("--stage-offset", type=int, default=0)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--dist-init-addr", help="Rendezvous host:port for the same engine")
    parser.add_argument("--port", type=int, default=20680)
    parser.add_argument("--mem", type=float, default=0.89)
    parser.add_argument("--chunk", type=int, choices=(-1, 128), default=-1)
    parser.add_argument("--pilot", action="store_true", help="Freeze a fresh natural continuation per prompt")
    parser.add_argument("--mtp", action="store_true", help="Also score the shifted NextN prefill on the tail")
    parser.add_argument("--timeout-sec", type=int, default=1800, help="Bound per-node wait loops")
    args = parser.parse_args(argv)
    info = members(0, args.pp, args.stage_offset, args.reduced, args.logical_pp)
    args.logical_pp = info["pp"]
    require(args.nnodes in (1, 2, 4) and 0 <= args.node_rank < args.nnodes and
            args.pp % args.nnodes == 0 and args.pp*TP // args.nnodes <= 8, "invalid node mapping")
    require(not args.stage_offset % args.pp, "inconsistent wave partition")
    require(not args.pilot or not info["segmented"], "segmented probes require fixed trajectories")
    require(0.5 <= args.mem <= 0.95 and 1024 <= args.port < 65400 and args.timeout_sec > 0, "run limits")
    if args.dist_init_addr is None:
        require(args.nnodes == 1, "need --dist-init-addr for a multi-node run")
        args.dist_init_addr = f"127.0.0.1:{args.port+25}"
    require(re.fullmatch(r"[A-Za-z0-9_.-]+:[0-9]{4,5}", args.dist_init_addr)
            and 1024 <= int(args.dist_init_addr.rsplit(":", 1)[1]) <= 65535, "rendezvous address")
    if args.reduced and not args.manifest_sha256:
        args.manifest_sha256 = REDUCED_MANIFEST
    require(re.fullmatch(r"[0-9a-f]{64}", args.manifest_sha256 or "")
            and (args.manifest_sha256 == REDUCED_MANIFEST) == args.reduced, "pin the correct manifest")
    args.model = args.model.resolve()
    args.cases = args.cases.resolve()
    args.out = args.out.resolve()
    require(not args.out.is_relative_to(args.model), "write outside the checkpoint")
    return args, info


def options(args, info, cfg):
    start = args.stage_offset
    plan = info["partition"][start:start+args.pp]
    shift = sum(info["partition"][:start])
    require(len(plan) == args.pp and cfg["num_hidden_layers"] == sum(info["partition"]), "model depth")
    if args.mtp:
        require(cfg.get("num_nextn_predict_layers") == 1 and cfg.get("mtp_share_parameters") is True
                and cfg.get("mtp_enable_hyper_connections") is True and cfg.get("enable_hc_head") is True,
                "checkpoint must specify a single shared, four-stream NextN head")
    override = dict(telechat_tp8_reference=False, use_fused_mhc=True,
                    use_fused_mhc_head=False, use_fused_situ_glu=False)
    if info["segmented"]:
        # The engine uses local layer IDs for its KV pool. Retain the precise
        # global hash and CMHC gamma layer cutoffs even after reindexing.
        override.update(num_hidden_layers=sum(plan),
                        num_hash_layers=max(0, cfg["num_hash_layers"]-shift),
                        cmhc_gamma_num_layers=cfg["cmhc_gamma_num_layers"]-shift)
    opts = dict(
        model_path=str(args.model), skip_tokenizer_init=True, device="npu",
        tp_size=TP, pp_size=args.pp, ep_size=EP, attention_backend="ascend",
        disable_cuda_graph=True, disable_radix_cache=True, disable_overlap_schedule=True,
        chunked_prefill_size=args.chunk, mem_fraction_static=args.mem,
        context_length=256, max_total_tokens=2048, max_running_requests=max(4, args.pp),
        log_level="info", random_seed=123, nnodes=args.nnodes, node_rank=args.node_rank,
        dist_init_addr=args.dist_init_addr, port=args.port, moe_a2a_backend="ascend_ops",
        json_model_override_args=json.dumps(override, sort_keys=True),
    )
    return opts, plan, shift


def set_runtime(plan):
    for name in ("XING4_TP_PRECISION", "XING4_TRACE_MLA", "XING4_TP_CAPTURE",
                 "XING4_TP8_CAPTURE_ROOT", "XING4_SINGLE_ROOT",
                 "SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE"):
        os.environ.pop(name, None)
    os.environ.update(SGLANG_PP_LAYER_PARTITION=",".join(map(str, plan)),
                      SGLANG_BLOCK_NONZERO_RANK_CHILDREN="0",
                      SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS="0",
                      SGLANG_RUST_SERVER="0", SGLANG_ENABLE_COLOCATED_BATCH_GEN="0",
                      SGLANG_ENABLE_EMBED_REPLICATION="0",
                      SGLANG_SHARED_EXPERT_TP1="1", SGLANG_NPU_USE_MLAPO="0",
                      SGLANG_ENABLE_FAST_INPUT_LOGPROBS="0",
                      SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS="0",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")


def check_cases(args, info, cases):
    require(not args.mtp or (not args.pilot and all(len(trajectory(c)) >= 3 for c in cases.values())),
            "NextN requires a scored trajectory with t+2 labels")
    require(not args.pilot or all(c["decode"] for c in cases.values()),
            "pilot uses decode lengths and needs at least one continuation per prompt")
    if args.pilot:
        outputs = {f"NAT_{name}{suffix}" for name in cases for suffix in ("", "_full")}
        require(len(outputs) == 2*len(cases), "pilot names would overwrite a natural trajectory")
    require(not info["segmented"] or not any(k.startswith("NAT_") for k in cases),
            "a partial head cannot sample natural tokens for a segmented probe")
    for name, case in cases.items():
        require(len(trajectory(case)) <= ENVELOPE and not name.startswith("__"), ("invalid case", name))


def signature(args, info, source, cases_sha, metadata):
    claim = dict(side="SG", metadata=metadata, input_sha256=cases_sha,
                 partition=info["partition"], physical_pp=args.pp, chunk=args.chunk,
                 pilot=args.pilot, mtp=args.mtp, code=source, envelope=ENVELOPE,
                 mc2=True, slot_proof=True, k_major=True, tile_six=True)
    return digest(json.dumps(claim, sort_keys=True, separators=(",", ":")).encode())


def wait(root, paths, deadline, offset):
    missing = set(paths)
    while missing:
        failures = list(root.glob(f"failure_{offset}_*.json"))
        require(not failures, ("peer failure", [p.name for p in failures]))
        missing = {p for p in missing if not p.is_file()}
        if missing and time.monotonic() >= deadline:
            raise TimeoutError(("missing files", [str(p) for p in sorted(missing)[:10]]))
        if missing:
            time.sleep(0.2)


def check_steps(steps, case, chunk):
    n, prompt = len(trajectory(case)), len(case["tokens"])
    cursor = 0
    phases = []
    for s in steps:
        start, stop, mode = s["start"], s["stop"], s["mode"]
        require(start == cursor and start < stop <= n, ("non-contiguous SG steps", start, stop, cursor))
        if start >= prompt:
            require(mode == "decode" and stop == start + 1, "cached decode required")
        else:
            require(mode == "prefill" and stop <= prompt, "unexpected prefill")
            require(stop == (prompt if chunk == -1 else min(start+chunk, prompt)), "chunk path not hit")
        cursor = stop
        phases.append([start, stop, mode])
    require(cursor == n, ("incomplete trajectory", cursor, n))
    return phases


def check_sampled_inputs(steps, case, sampled):
    """Check what the scheduler supplied before teacher forcing the current token."""
    require(isinstance(sampled, list) and len(sampled) == len(case["decode"])+1 and
            all(type(t) is int and 0 <= t < V for t in sampled), "invalid sampled token sequence")
    supplied = []
    for step in steps:
        if step["mode"] == "decode":
            require(type(step["engine_token"]) is int, "missing sampled input")
            supplied.append(step["engine_token"])
        else:
            require(step["engine_token"] is None, "sampled token in prefill")
    require(supplied == sampled[:-1], "scheduler input and preceding sampled token differ")


def same_sample_suffix(left, right):
    """Same total history, possibly different prompt cuts. Compare common sample positions."""
    common = min(len(left), len(right))
    require(common > 0, "missing greedy continuation")
    return left[-common:] == right[-common:]


def boundary_claim(job, case, rank, start, stop, mode, ids, size):
    """Bind the same-side residual to the source stage, position, and causal prefix."""
    require(stop <= len(ids) and 0 <= start < stop and size == (stop-start+TP-1)//TP,
            "invalid residual extent")
    return dict(side="SG", job=job, case=case, rank=rank, start=start, stop=stop,
                mode=mode, dtype="BF16", shape=[size, MULT*H],
                prefix=array_hash(np.asarray(ids[:stop], dtype="<i4")))


def publish(path, claim, words):
    require(words.dtype == np.dtype("<u2") and list(words.shape) == claim["shape"],
            "bad BF16 handoff layout")
    require(not np.any((words & 0x7f80) == 0x7f80), "nonfinite handoff")
    with path.open("xb") as f:
        np.save(f, words, allow_pickle=False)
    record = dict(**claim, sha256=array_hash(words))
    write(path.with_suffix(".json"), record)
    return record


def resume(path, claim):
    record = read(path.with_suffix(".json"))
    words = np.load(path, allow_pickle=False)
    require(words.dtype == np.dtype("<u2") and list(words.shape) == claim["shape"] and
            record == dict(**claim, sha256=array_hash(words)), "wrong SG wave boundary")
    require(not np.any((words & 0x7f80) == 0x7f80), "nonfinite handoff")
    return record, words
