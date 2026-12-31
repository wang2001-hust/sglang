"""Allocate sharded GPTModel parameters and load only the local expert banks."""
import copy
import functools
import importlib
import inspect
import math
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import mindspore as ms

from x4_layout import EP, H, E, F, ENVELOPE, require, array_hash, digest, write
from x4_weights import owned_keys
from x4_ms_model import make_model
from x4_ms_weights import _source


@functools.lru_cache(maxsize=1)
def bf16_numpy_dtype():
    import mindspore as ms

    arr = ms.Tensor([1.0], dtype=ms.bfloat16).asnumpy()
    if arr.dtype.itemsize == 2 and arr.view("<u2")[0] == 0x3F80:
        return arr.dtype
    return None


def bf16_values(bits):
    dtype = bf16_numpy_dtype()
    if dtype is not None:
        return bits.view(dtype)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def bounded(config, degree=EP):
    """Limit the initial allocation until the actual EP placement is known."""
    from mindformers.pynative.transformers.moe.experts import GroupedMLP
    tmp = copy.copy(config)
    tmp.num_moe_experts = degree
    cell = GroupedMLP(tmp)
    cell.config, cell.num_local_experts = config, E // degree
    return cell


def load_dense(net, bank, cfg):
    mapping = {}
    for name, param in net.parameters_and_names():
        if re.search(r"\.mlp\.experts\.(?:weight|w)[12]$", name):
            continue
        shape = tuple(param.shape)
        sources = []

        def read(key):
            sources.append(key)
            return bank.read(key)

        value = _source(name, shape, cfg, read)
        if value.shape != shape:
            raise ValueError((name, value.shape, shape))
        if name.endswith(".tid2eid"):
            require(value.dtype.kind in "iu" and value.min() >= 0 and value.max() < E and
                    np.all(np.diff(np.sort(value, axis=1), axis=1) > 0), ("hash table", name))
        param.set_data(ms.Tensor(np.ascontiguousarray(value), dtype=param.dtype))
        mapping[name] = dict(sources=sources, shape=list(shape), dtype=str(param.dtype),
                             requires_grad=bool(param.requires_grad))
        del value
    return mapping


def bind_experts(layers, topo, mesh, bank):
    from hyper_parallel import DTensor
    from hyper_parallel.core.dtensor.placement_types import Shard
    first, end = topo["experts"]
    for i, layer in layers.items():
        cell = layer.mlp.experts
        prefix_layer = f"layers.{i}." if i < bank.cfg["num_hidden_layers"] else "mtp.0."
        for key, shape in (("weight1", (2*F, H)), ("weight2", (H, F))):
            # Stream in HF row order, then transpose the two inner dimensions
            # on the device. Host-side 7168-strided stores dominate loading.
            raw = np.empty((end-first, *shape), dtype="<u2")
            for j in range(first, end):
                prefix = prefix_layer + f"ffn.experts.{j}."
                if key == "weight1":
                    raw[j-first, :F] = bank.read(prefix + "w1.weight", raw=True)
                    raw[j-first, F:] = bank.read(prefix + "w3.weight", raw=True)
                else:
                    raw[j-first] = bank.read(prefix + "w2.weight", raw=True)
            old = getattr(cell, key)
            require(isinstance(old, DTensor) and old.dtype == ms.bfloat16, ("EP weight", i, key))
            # from_local avoids materializing all 384 experts on every NPU.
            value = ms.Tensor(bf16_values(raw), dtype=ms.bfloat16).transpose(0, 2, 1).contiguous()
            dt = DTensor.from_local(value, mesh["ep"], (Shard(0),))
            setattr(cell, key, ms.Parameter(dt, name=old.name, requires_grad=old.requires_grad))
            new = getattr(cell, key)
            if not isinstance(new, DTensor) or tuple(new.to_local().shape) != (end-first, shape[1], shape[0]):
                raise ValueError((i, key, type(new), new.shape))
            # Independent checkpoint and loaded-device fingerprints per expert.
            # Three fixed rows per matrix include both gate and up projections.
            sample = (0, shape[0]//2, shape[0]-1)
            expect = np.ascontiguousarray(raw[:, sample, :]).view("<u2")
            loaded = ms.ops.gather(new.to_local(), ms.Tensor(sample, ms.int32), 2)
            got = loaded.transpose(0, 2, 1).astype(ms.float32).asnumpy().copy()
            np.testing.assert_array_equal(got.view("<u4"), expect.astype("<u4") << 16)
            topo.setdefault("expert_samples", {})[f"{i}.{key}"] = [
                array_hash(got[z]) for z in range(end-first)]
            ms.runtime.synchronize()
            del dt, value, raw, expect, got, loaded
        print("LOADED", i, first, end, time.time(), flush=True)
        memory(topo, f"experts_{i}")


def shapes_of(net):
    result = {}
    for name, p in net.parameters_and_names():
        a = local(p)
        result[name] = [list(a.shape), str(a.dtype), str(getattr(p, "placements", ""))]
    return result


def memory(info, phase):
    """Best-effort allocator counters. A missing counter never fabricates a peak."""
    counters = {}
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        getter = getattr(ms.runtime, name, None)
        if callable(getter):
            try:
                counters[name] = int(getter())
            except (TypeError, RuntimeError, ValueError, AttributeError) as exc:
                counters[name] = type(exc).__name__
    info.setdefault("memory_bytes", {})[phase] = counters
    print("ALLOCATOR", phase, counters, flush=True)


def build(args, info, mesh, bank, dst):
    import mindformers
    import hyper_parallel
    import cmhc_hooks as mhc
    from mindformers.pynative.transformers.moe import moe_layer
    from x4_capture import Capture, tile_six, watch_mc2
    from check_vendor import activate_ms_vendor
    activate_ms_vendor(ms)

    par = importlib.import_module("mindformers.pynative.base_models.gpt.parallelize")
    require(mhc.FUSED and mhc.MODE == "vendor", "require a paired, validated CMHC binding")
    capture = Capture(info)
    cfg = dict(bank.cfg)
    if not args.mtp:
        cfg.update(num_nextn_predict_layers=0, mtp_enable_hyper_connections=False)
    require(cfg["use_fused_mhc"] and cfg["enable_cmhc"], "CMHC model flags")
    first, last = info["layers"][0], info["layers"][-1]
    expected = owned_keys(bank, info, args.mtp)
    incoming = sum(math.prod(bank.keys[k][2]) * bank.keys[k][3].itemsize for k in expected)
    require(incoming < 67 << 30, ("unexpected static weight size", incoming))
    print("START", info["rank"], first, last, len(expected), incoming, flush=True)
    memory(info, "before_model")
    with patch.object(moe_layer, "GroupedMLP", bounded):
        net = make_model(cfg, layer_start=first, layer_end=last)
    tail = info["stage"] == info["pp"]-1
    require((net.pre_process, net.post_process, net.mtp_process) ==
            (info["stage"] == 0, tail, args.mtp and tail), "unexpected stage boundary")
    layers = {i: net.decoder.layers[i] for i in info["layers"]}
    if net.mtp_process:
        require(net.config.mtp_loss_scaling_factor == 0.1, "MTP loss scale")
        info["mtp_loss_scaling_factor"] = net.config.mtp_loss_scaling_factor
        require(len(net.mtp.layers) == 1 and net.config.mtp_share_parameters and
                net.config.mtp_enable_hyper_connections, "MTP structure")
        layers[bank.cfg["num_hidden_layers"]] = net.mtp.layers[0].transformer_layer
    info.update(executed_layers=list(layers), mtp=bool(net.mtp_process), mtp_requested=args.mtp,
                config=bank.config_sha256, manifest=bank.manifest_sha256, metadata=bank.metadata,
                pre_process=bool(net.pre_process), post_process=bool(net.post_process),
                checkpoint_source_bytes=incoming, cases={})
    write(dst / "dense_mapping.json", load_dense(net, bank, cfg))
    print("DENSE", info["rank"], len(bank.used), flush=True)
    model = SimpleNamespace(model=net)
    par.apply_non_moe_tp(model, mesh["tp"], enable_ep=True, enable_mc2=True)
    for i, layer in layers.items():
        layer.mlp.experts.probe_layer = i
    with patch.object(par, "ExpertParallel", capture.ep_class(par.ExpertParallel)):
        par.apply_moe_ep_tp(model, mesh["tp"], mesh["ep"], moe_token_dispatcher_type="alltoall",
                            expert_async_d2h=False, expert_comm_overlap=False, use_safe_tokens=True)
    memory(info, "after_tp_ep")
    bind_experts(layers, info, mesh, bank)
    require(bank.used == expected, ("checkpoint coverage", info["rank"],
                                   sorted(expected - bank.used)[:8], sorted(bank.used - expected)[:8]))
    bank.validate_unchanged()
    write(dst / "source_digests.json", dict(sorted(bank.digests.items())))
    # One call instruments the shared CMHC bindings for both trunk and MTP layers.
    view = SimpleNamespace(decoder=SimpleNamespace(layers=layers))
    info["mhc"] = mhc.prepare_ms(view, list(layers), capture)
    net.set_train(True)
    net.return_logits = not args.native_loss
    require(net.training and all(layer.training for layer in layers.values()), "training mode")
    capture.install(net, layers)
    projections = {}
    for i, layer in layers.items():
        tile_six(layer.mlp.experts, capture, i)
        projections[i] = []
        for field in ("linear_qb", "linear_kvb", "linear_proj"):
            proj = getattr(layer.self_attention, field)
            projections[i].append(type(proj).__name__)
            require(type(proj).__name__ == "MC2Linear", ("missing MC2", i, field))
            watch_mc2(proj, f"{i}.{field}", capture.calls, dst / "failed_mc2.json")
    targets = (par, par.ExpertParallel, type(net), type(layer), type(layer.self_attention),
               type(proj), type(layer.mlp.experts), type(layer.mlp.router), type(layer.attn_hc),
               make_model, _source, mhc)
    paths = {Path(inspect.getfile(item)).resolve() for item in targets}
    info.update(model=str(type(net)), training=net.training, return_logits=net.return_logits,
                native_loss=args.native_loss, backward=False, optimizer=False,
                mindformers=mindformers.__file__, hyper_parallel=hyper_parallel.__file__,
                num_tensors=len(bank.used), source_table_sha256=digest((dst/"source_digests.json").read_bytes()),
                shapes=shapes_of(net), trainable_parameters=sum(p.requires_grad for p in net.get_parameters()),
                mc2=True, projections=projections, tile_six=True, envelope=ENVELOPE, slot_proof=True,
                code={str(path): digest(path.read_bytes()) for path in sorted(paths)})
    require(info["trainable_parameters"] > 0, "missing trainable parameters")
    write(dst / "topology.json", info)
    ms.runtime.synchronize()
    print("READY", info["rank"], time.time(), flush=True)
    return net, capture
