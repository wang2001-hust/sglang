"""Explicit CMHC selection and rank-local evidence for PP stages of unequal size."""
import functools
import hashlib
import os
from pathlib import Path

import numpy as np

from check_vendor import selection, require, sha, mapped_vendor

MODE = os.environ.get("X4_MHC_MODE", "")
require(MODE in {"post-only", "vendor"}, "select X4_MHC_MODE=post-only or vendor")
FUSED = MODE == "vendor"
ROLES = ("attn", "ffn")
_POST = _PRE = 0


def identity():
    if not FUSED:
        return dict(mode=MODE, pre="small_ops", post="npu_mhc_post", handoff="bf16")
    _, library = selection(os.environ)
    pin = os.environ["X4_CMHC_PIN"]
    require(sha(library) == pin, "CMHC build digest mismatch")
    import json
    from pre_contract import gate
    cert = gate(json.loads((Path(os.environ["X4_CMHC_BRIDGE"])/"bridge.json").read_bytes()))
    return dict(mode=MODE, proof_sha256=cert, pre="aclnnMhcPreCmhc", post="npu_mhc_post", handoff="bf16",
                vendor_sha256=pin, library=str(library))


@functools.lru_cache(maxsize=1)
def loaded():
    if not FUSED:
        return False
    mapped_vendor()
    return True


def fingerprint(values):
    out = {}
    for name, arr in values.items():
        x = np.ascontiguousarray(arr, dtype="<f4")
        require(np.isfinite(x).all(), "nonfinite CMHC parameter")
        out[name] = dict(shape=list(x.shape), sha256=hashlib.sha256(x.view(np.uint8)).hexdigest())
    require([out[k]["shape"] for k in ("phi","alpha","bias","perm")] ==
            [[32,28672],[3],[32],[24,4,4]], "CMHC layout")
    return out


def params_ms(net, layers):
    import mindspore as ms
    from mindformers.pynative.transformers.hyper_connection import _to_local
    raw = lambda t: _to_local(t).astype(ms.float32).asnumpy()
    result = {}
    for i in layers:
        for role in ROLES:
            hc = getattr(net.decoder.layers[i], role + "_hc")
            result[f"{role}_{i}"] = fingerprint(dict(
                phi=raw(hc.mapping_proj.weight), bias=raw(hc.bias),
                alpha=np.concatenate([raw(a) for a in [hc.alpha_pre, hc.alpha_post, hc.alpha_res]]),
                perm=raw(hc._get_permutations(ms.float32))))
    return result


def params_sg(model):
    raw = lambda t: t.detach().float().cpu().numpy()
    result = {}
    for i in range(model.start_layer, model.end_layer):
        for role in ROLES:
            hc = getattr(model.layers[i], role + "_hc")
            result[f"{role}_{i}"] = fingerprint(dict(
                phi=raw(hc.hc_fn), bias=raw(hc.hc_base), alpha=raw(hc.hc_scale),
                perm=raw(hc.basis.view(-1, 4, 4))))
    return result


def tap_ms(hc, capture, role, layer):
    orig = hc.construct

    @functools.wraps(orig)
    def observe(*args, **kwargs):
        result = orig(*args, **kwargs)
        for name, item in zip(("hin", "hres", "hpost"), result, strict=True):
            capture.save(f"{role}_{name}_{layer}", item)
        return result
    object.__setattr__(hc,"construct",observe)


def prepare_ms(net, layers, capture):
    import mindspore as ms
    from mindformers.pynative.transformers import hyper_connection as hp
    post = hp.npu_mhc_post
    pre = hp.npu_mhc_pre_cmhc
    require(post is not None and (not FUSED or pre is not None), "missing HyperParallel bindings")

    def count_post(*args, **kwargs):
        global _POST
        out = post(*args, **kwargs)
        require(out.dtype == ms.bfloat16, "post type")
        _POST += 1
        return out

    def count_pre(*args, **kwargs):
        global _PRE
        from pre_contract import EPS, layouts
        require(len(args) == 5 and kwargs.get("gamma") is None and
                kwargs.get("hc_eps") == kwargs.get("norm_eps") == EPS and
                args[0].dtype == ms.bfloat16 and all(t.dtype == ms.float32 for t in args[1:])
                and tuple(args[0].shape[1:]) == (1, 4, 7168)
                and [tuple(t.shape) for t in args[1:]] == [(32,28672),(3,),(32,),(24,4,4)],
                "unexpected MindFormers CMHC input or parameter layout")
        out = pre(*args, **kwargs)
        spec = layouts(int(args[0].shape[0]))
        require(len(out) == 7 and all(list(z.shape) == d["shape"] and
                z.dtype == (ms.bfloat16 if i == 0 else ms.float32)
                for i, (z, d) in enumerate(zip(out, spec, strict=True))), "pre return")
        _PRE += 1
        return out

    # Only the child process is instrumented. The original registered kernels execute.
    hp.npu_mhc_post = count_post
    if FUSED:
        hp.npu_mhc_pre_cmhc = count_pre
    for i in layers:
        for role in ROLES:
            hc = getattr(net.decoder.layers[i], role + "_hc")
            want = hp.FusedCMHCHyperConnectionModule if FUSED else hp.HyperConnectionModule
            require(type(hc) is want and hc.enable_cmhc and not hc.megatron_compatibility
                    and hc.n == 4 and hc.dtype == ms.bfloat16, "MS HC settings")
            if not FUSED:
                hc.output_cell = hp.FusedHyperConnectionOutputCell(hc.n, hc.hidden_size, hc.dtype)
            require(type(hc.output_cell) is hp.FusedHyperConnectionOutputCell, "native post")
            tap_ms(hc, capture, role, i)
    return dict(**identity(), parameters=params_ms(net, layers), layers=list(layers))


def prepare_sg(record):
    import torch
    import torch_npu
    from sglang.srt.layers.telechat_npu import get_telechat_op
    post = get_telechat_op("npu_mhc_post")
    require(post is not None and (post is getattr(torch_npu, "npu_mhc_post", None) or
            post is getattr(torch.ops.npu, "npu_mhc_post", None)), "no native MhcPost")
    record.mhc_post = post
    if FUSED:
        from torch_bridge import Bridge
        record.mhc_bridge = Bridge(os.environ["X4_CMHC_BRIDGE"], pin=os.environ["X4_CMHC_PIN"])
    record.mhc_info = identity()


def pre_sg(record, hc, x, role, layer):
    import torch
    global _PRE
    require(hc.cmhc and hc.n == 4 and not hc.megatron and bool(hc.fused_precision) == FUSED,
            "SG HC settings")
    if FUSED:
        require(not hc.tp8_reference, "unexpected TP8 precision override")
        n = x.shape[0]
        out = record.mhc_bridge.pre(x.reshape(n, 1, 4, 7168).to(torch.bfloat16).contiguous(),
                    hc.hc_fn.float().contiguous(), hc.hc_scale.float().contiguous(),
                    hc.hc_base.float().contiguous(), perm_mats=hc.basis.reshape(24, 4, 4).float().contiguous(),
                    hc_eps=1e-6, norm_eps=hc.norm_eps)
        hin, post, res = out[:3]
        result = hin.reshape(n, 7168), res.reshape(n, 16), post.reshape(n, 4), False
        _PRE += 1
    else:
        hc.tp8_reference = True
        result = hc.hc_pre(x, None, None)
    for name, item in zip(("hin", "hres", "hpost"), result[:3], strict=True):
        record.save(f"{role}_{name}_{layer}", item)
    return result


def post_sg(record, h, x, res, post):
    import torch
    global _POST
    t = h.shape[0]
    result = record.mhc_post(x.reshape(t, 4, 7168).to(torch.bfloat16).contiguous(),
                  res.reshape(t, 4, 4).float().contiguous(), h.to(torch.bfloat16).contiguous(),
                  post.reshape(t, 4).float().contiguous())
    require(result.dtype == torch.bfloat16 and tuple(result.shape) == (t, 4, 7168), "SG post output")
    _POST += 1
    return result.flatten(1)


def start():
    return _PRE, _POST


def finish(begin, layers):
    p, q = _PRE - begin[0], _POST - begin[1]
    require(len(layers) > 0 and len(layers) == len(set(layers)), "empty or duplicate local layer IDs")
    require(q == 2*len(layers) and p == (q if FUSED else 0), ("operator count", p, q, list(layers)))
    return dict(mode=MODE, pre_calls=p, post_calls=q, vendor_mapped=loaded())
