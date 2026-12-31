"""Real MindFormers ParallelDims, local TP/EP and ordered HCCL PP probes."""
import json
import os
import socket

import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.communication import init, get_rank, get_group_size
from mindspore.communication.management import get_world_rank_from_group_rank

from x4_layout import (
    TP, EP, CP, H, MULT, ENVELOPE, require, members, physical_groups, array_hash, mesh_pattern,
)

ROWS = ENVELOPE // TP
STATE_SHAPE = (ROWS, 1, H * MULT)


def setup(args):
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    queue = os.environ.get("XING4_ACLNN_QUEUE", "0")
    require(queue.isdecimal(), "ACLNN queue")
    from mindspore.device_context.ascend.op_tuning import aclnn_cache
    aclnn_cache(enable_global_cache=False, cache_queue_length=int(queue))
    init()
    ms.set_seed(123)
    from mindformers.pynative.distributed.parallel_dims import ParallelDims
    if not args.mesh_only:
        from check_vendor import activate_ms_vendor
        activate_ms_vendor(ms)

    rank = get_rank()
    info = members(rank, args.pp, args.stage_offset, args.reduced, args.logical_pp)
    require(get_group_size() == info["physical_world"], ("world size", get_group_size()))
    if args.expected_node is not None:
        require(rank // 8 == args.expected_node, ("node assignment", rank, args.expected_node))
    dims = ParallelDims(dp_replicate=1, dp_shard=1, cp=CP, tp=TP, pp=args.pp,
                        ep=EP, world_size=info["physical_world"], efsdp=1)
    dims.build_mesh()
    mesh = {}
    info.update(device=ms.get_context("device_id"), hostname=socket.gethostname(),
                pid=os.getpid(), version=ms.__version__, groups={}, aclnn_queue=queue,
                visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
    for axis, expected in physical_groups(info).items():
        mesh[axis] = sub = dims.get_mesh(axis)
        group = sub.get_group()
        actual = [get_world_rank_from_group_rank(group, k) for k in range(get_group_size(group))]
        require(actual == expected and actual[sub.get_local_rank()] == rank and
                get_rank(group) == sub.get_local_rank(), ("mesh", rank, axis, expected, actual))
        info["groups"][axis] = dict(name=str(group), ranks=actual, local=get_rank(group))
    print("MESH", json.dumps(info), flush=True)
    return info, mesh


def validate_traffic(info, mesh):
    """Verify exact group membership using live values, then pass BF16 state between stages."""
    rank, lane = info["physical_rank"], info["lane"]
    groups = physical_groups(info)
    x = ms.Tensor(np.full((TP, 1, 16), rank + 1, dtype=np.float32))
    out = ms.ops.ReduceScatter(ms.ops.ReduceOp.SUM, group=mesh["tp"].get_group())(x)
    require(np.all(out.asnumpy() == sum(r + 1 for r in groups["tp"])), "TP reduce scatter")
    send = ms.Tensor(np.arange(EP, dtype=np.float32) + 10*rank)
    recv = mint.zeros_like(send)
    mint.distributed.all_to_all_single(recv, send, group=mesh["ep"].get_group())
    np.testing.assert_array_equal(recv.asnumpy(), np.array(groups["ep"])*10 + lane)
    stage = info["physical_stage"]
    proof = dict(tp_reduce_scatter=True, ep_alltoall=True, pp_dtype="BF16",
                 state_shape=list(STATE_SHAPE), send=None, receive=None)
    group = mesh["pp"].get_group()
    raw = mesh_pattern(lane, STATE_SHAPE)
    if stage:
        state = mint.zeros(STATE_SHAPE, dtype=ms.bfloat16)
        mint.distributed.irecv(state, src=rank-TP, group=group).wait()
        got = state.astype(ms.float32).asnumpy()
        np.testing.assert_array_equal(got, (raw + stage - 1).astype(np.float32))
        proof["receive"] = dict(src=rank-TP, sha256=array_hash(got))
    if stage + 1 < info["physical_pp"]:
        value = (raw + stage).astype(np.float32)
        state = ms.Tensor(value, ms.bfloat16)
        mint.distributed.isend(state.contiguous(), dst=rank+TP, group=group).wait()
        proof["send"] = dict(dst=rank+TP, sha256=array_hash(value))
    ms.runtime.synchronize()
    mint.distributed.barrier()
    info["traffic"] = proof
    print("MESH_OK", rank, flush=True)
