"""Resolve this exact SGLang launch and verify checkpoint headers without starting workers."""
from __future__ import annotations

import inspect
import math
import os
from pathlib import Path
from unittest.mock import patch

from sg_full import (FullBank, arguments, check_cases, digest, load_cases, options, require,
                     set_runtime, write)
from x4_layout import E, EP, F, H, TP, members
from x4_sg_load import local_keys
from x4_weights import owned_keys


def validate_hosts(view, ranges, local_device):
    """Run the engine's placement helpers against the resolved parallel view."""
    width = view.tp_size*view.pp_size//view.nnodes
    hosts = []
    for node in range(view.nnodes):
        stages, lanes, pp_local, tp_local = ranges(node)
        ranks, devices = [], []
        for stage in stages:
            for lane in lanes:
                ranks.append(stage*view.tp_size + lane)
                devices.append(local_device(stage, lane, pp_local, tp_local,
                                            base_gpu_id=view.base_gpu_id, gpu_id_step=view.gpu_id_step))
        require(ranks == list(range(node*width, (node+1)*width)) and devices == list(range(width)),
                ("unexpected engine placement", node, ranks, devices))
        hosts.append(dict(node_rank=node, physical_ranks=ranks, devices=devices))
    return hosts


def wave_inventory(args, info, bank, plan, shift, indices):
    """Tally payload reads. Only the routed matrix bytes are a device lower bound."""
    rows = []
    for rank in range(TP*args.pp):
        who = members(rank, args.pp, args.stage_offset, args.reduced, args.logical_pp)
        first, end = indices(sum(plan), who["physical_stage"], args.pp)
        require(who["layers"] == list(range(shift+first, shift+end)), ("PP interval", rank))
        actual, shadow = local_keys(bank, who)
        tail = who["stage"] == info["pp"]-1 and args.mtp
        if tail:
            actual = owned_keys(bank, who, True)
        sizes = {}
        for key in actual | shadow:
            _, _, shape, dtype, _ = bank.keys[key]
            sizes[key] = math.prod(shape)*dtype.itemsize
        routed = sum(b for k, b in sizes.items() if ".ffn.experts." in k)
        require(routed == (end-first+int(tail)) * (E//EP) * 3*F*H*2, ("routed payload", rank))
        rows.append(dict(rank=who["rank"], physical_rank=rank, stage=who["stage"],
                         layers=who["layers"], expert_range=who["experts"], mtp=tail,
                         tensors=len(actual), shadow=sorted(shadow), source_bytes=sum(sizes.values()),
                         routed_matrix_bytes=routed, largest_input_bytes=max(sizes.values())))
    return rows


def resolve():
    args, info = arguments()
    require(not args.out.exists(), "use a new JSON report name")
    bank = FullBank(args.model, args.manifest_sha256, args.reduced)
    cases = load_cases(args.cases)
    check_cases(args, info, cases)
    opts, plan, shift = options(args, info, bank.cfg)
    set_runtime(plan)
    import torch.distributed as dist
    from sglang.srt.arg_groups.model_override_base import resolved_view
    from sglang.srt.distributed.utils import get_pp_indices
    from sglang.srt.entrypoints import engine
    from sglang.srt.runtime_context import parallel_widths_of, launch_world_size_of
    from sglang.srt.server_args import ServerArgs
    repo = Path(os.environ.get("X4_REPO", "/workspace/sglang")).resolve(strict=True)
    paths = [Path(inspect.getfile(obj)).resolve() for obj in
             (ServerArgs, resolved_view, parallel_widths_of, get_pp_indices,
              engine._calculate_rank_ranges, engine.compute_local_gpu_id)]
    require(all(p.is_relative_to(repo/"python") for p in paths), "unexpected SGLang package")
    require(not dist.is_initialized(), "expected no process group")
    with patch.object(dist, "init_process_group", side_effect=RuntimeError("preflight is offline")) as init:
        server = ServerArgs(**opts)
        server.resolve_once()
        server.check_server_args()
        view = resolved_view(server)
        dims, world = parallel_widths_of(view), launch_world_size_of(view)
        geometry = dict(tp_size=TP, pp_size=args.pp, attn_cp_size=1, attn_dp_size=1,
                        ep_size=EP, moe_dp_size=1, nnodes=args.nnodes, node_rank=args.node_rank,
                        dcp_size=1, disable_overlap_schedule=True, disable_radix_cache=True,
                        chunked_prefill_size=args.chunk, moe_a2a_backend="ascend_ops")
        for key, value in geometry.items():
            require(getattr(view, key) == value, ("unexpected override", key, getattr(view, key)))
        require(world == TP*args.pp and dims["attn_tp_size"] == TP
                and dims["moe_tp_size"] == 1 and dims["moe_ep_size"] == EP, ("widths", dims))
        with patch.object(engine, "get_parallel", return_value=view):
            hosts = validate_hosts(view, engine._calculate_rank_ranges, engine.compute_local_gpu_id)
        workers = wave_inventory(args, info, bank, plan, shift, get_pp_indices)
        require(not init.called and not dist.is_initialized(), "unexpected process group operation")
    bank.validate_unchanged()
    require(not bank.used, "preflight must not read tensor payloads")
    report = dict(resolved=geometry, derived=dims, physical_world=world, hosts=hosts, workers=workers,
                  partition=plan, logical_partition=info["partition"], stage_offset=args.stage_offset,
                  segmented=info["segmented"], checkpoint=bank.metadata, mtp=args.mtp, pilot=args.pilot,
                  cases=len(cases), max_source_bytes=max(row["source_bytes"] for row in workers),
                  max_routed_matrix_bytes=max(row["routed_matrix_bytes"] for row in workers),
                  code={str(p): digest(p.read_bytes()) for p in paths},
                  physical_launch=False, forward=False, production_accepted=False)
    write(args.out, report)
    print("SG_PREFLIGHT_OK", "pp", args.pp, "world", world, "local layers", plan,
          "peak routed weight lower bound (GiB)", round(report["max_routed_matrix_bytes"]/(1<<30), 3))


if __name__ == "__main__":
    os.umask(0o077)
    resolve()
