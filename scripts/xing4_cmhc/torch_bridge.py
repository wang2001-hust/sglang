"""Explicit ACLNN access from PyTorch for isolated, eager validation.

The bridge uses the allocating tensor's current NPU stream, retains storage and
the workspace, and synchronizes before releasing any descriptor. It is not a
graph-capture or latency optimization. PreCmhc never falls back to Triton.
"""
from contextlib import ExitStack
import ctypes as C
import json
import math
import os
from pathlib import Path

from check_vendor import inspect_vendor, owner, require, sha

P = C.c_void_p
U = C.c_uint64
L = C.c_int64
D = C.c_double
I = C.c_int


def bind(lib, name, returns, *args):
    f = getattr(lib, name)
    f.argtypes, f.restype = list(args), returns
    return f


def fp(fn):
    return C.cast(fn, P)


class Bridge:
    def __init__(self, folder, *, post_only=False, pin=None, operator_probe=False):
        home = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
        folder = Path(folder).resolve(strict=True)
        meta = json.loads((folder / "bridge.json").read_text())
        so = folder / "x4_bridge.so"
        require(meta["cann"] == str(home) and meta["post_only"] is post_only
                and meta["bridge"] == sha(so) and meta["source"] == sha(Path(__file__).with_name("op_bridge.cc"))
                and meta["post_header"] == sha(home / "include/aclnnop/aclnn_mhc_post.h"), "bridge identity")
        self.meta = meta
        self.vendor = None
        self.library = C.CDLL(str(so), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        lib = self.library
        require(owner(lib.aclCreateTensor) == (home / "lib64/libnnopbase.so").resolve(strict=True),
                "aclCreateTensor provider from a different toolkit")
        self.create = bind(lib, "x4_tensor", P, P, I, C.POINTER(L), C.POINTER(L), U)
        self.release = bind(lib, "x4_release", I, P)
        self.execute = bind(lib, "x4_execute", I, P, P, U, P, P)
        self.post_query = bind(lib, "x4_post_prepare", I, P, C.POINTER(P), C.POINTER(U), C.POINTER(P))
        post_path = (home / "lib64/libopapi.so").resolve(strict=True)
        self.native = C.CDLL(str(post_path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        for name in ("aclnnMhcPostGetWorkspaceSize", "aclnnMhcPost"):
            require(owner(getattr(self.native, name)) == post_path, "native post owner")
        self.calls = {"post": 0, "cmhc": 0}
        if not post_only:
            require(pin and pin == meta["vendor"]["sha256"], "missing vendor pin")
            from pre_contract import gate
            self.proof = gate(meta, paired=not operator_probe)
            self.vendor, resolved = inspect_vendor(os.environ, pin)
            require(meta["vendor"] == resolved, "vendor mismatch")
            self.pre_query = bind(lib, "x4_cmhc_prepare", I, P, C.POINTER(P), D, D,
                                  C.POINTER(U), C.POINTER(P))

    def _launch(self, mode, tensors, *scalar):
        import torch
        device = tensors[0].device
        require(device.type == "npu" and torch.npu.current_device() == device.index, "NPU device")
        require(all(z.device == device and z.is_contiguous() and z.numel() > 0
                    and z.dtype in (torch.bfloat16, torch.float32) for z in tensors), "tensor layout")
        require(not torch.is_grad_enabled(), "inference bridge requires no_grad")
        stream = torch.npu.current_stream(device)
        stream.synchronize()
        if mode == "post":
            dso, op, query = self.native, "aclnnMhcPost", self.post_query
        else:
            require(mode == "cmhc" and self.vendor is not None, "CMHC disabled")
            dso, op, query = self.vendor, "aclnnMhcPreCmhc", self.pre_query
        descriptors, retain = [], []
        with ExitStack() as scope:
            for z in tensors:
                shape = (L * z.ndim)(*z.shape)
                stride = (L * z.ndim)(*z.stride())
                retain.append((shape, stride))
                ptr = self.create(z.data_ptr(), int(z.dtype == torch.bfloat16), shape, stride, z.ndim)
                require(ptr, "aclCreateTensor")
                descriptors.append(ptr)
                scope.callback(self.release, ptr)
            args = (P * len(descriptors))(*descriptors)
            size, executor = U(), P()
            status = query(fp(getattr(dso, op + "GetWorkspaceSize")), args, *scalar,
                           C.byref(size), C.byref(executor))
            require(status == 0 and executor.value, (op, "workspace", status))
            require(size.value <= (1 << 30), (op, "workspace too large for probe", size.value))
            scratch = torch.empty(size.value, dtype=torch.uint8, device=device) if size.value else None
            ptr = scratch.data_ptr() if scratch is not None else None
            try:
                status = self.execute(fp(getattr(dso, op)), ptr, size.value,
                                      executor, stream.npu_stream)
                require(status == 0, (op, "execute", status))
            finally:
                stream.synchronize()
        self.calls[mode] += 1

    def post(self, x, res, h, post):
        import torch
        rows = tuple(x.shape[:-2])
        require(x.ndim in (3, 4) and x.shape[-2:] == (4, 7168) and
                res.shape == rows + (4, 4) and h.shape == rows + (7168,)
                and post.shape == rows + (4,), "post geometry")
        require(x.dtype == h.dtype == torch.bfloat16 and
                res.dtype == post.dtype == torch.float32, "post dtypes")
        out = torch.empty_like(x)
        self._launch("post", (x, res, h, post, out))
        return out

    def pre(self, x, phi, alpha, bias, *, perm_mats, hc_eps, norm_eps):
        import torch
        from pre_contract import TAILS, SIZES, EPS
        require(self.vendor is not None and self.meta["post_only"] is False and self.proof,
                "no certified PreCmhc vendor")
        require(x.ndim == 4 and x.shape[1:] == (1, 4, 7168) and x.shape[0] in SIZES
                and x.dtype == torch.bfloat16, "CMHC shape or dtype")
        require(phi.shape == (32, 28672) and alpha.shape == (3,) and bias.shape == (32,) and
                perm_mats.shape == (24, 4, 4) and all(w.dtype == torch.float32
                for w in (phi, alpha, bias, perm_mats)), "CMHC parameters")
        require(all(math.isfinite(e) and e == EPS for e in (hc_eps, norm_eps)), "CMHC epsilon")
        shape = tuple(x.shape[:2])
        output = [torch.empty(shape + tail, dtype=torch.bfloat16 if j == 0 else torch.float32,
                              device=x.device)
                  for j, tail in enumerate(TAILS)]
        self._launch("cmhc", [x, phi, alpha, bias, perm_mats, *output], hc_eps, norm_eps)
        return tuple(output)
