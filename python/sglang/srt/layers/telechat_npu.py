"""Lazy NPU operator selection for TeleChat4. No imports on the CPU path."""

from functools import lru_cache

import torch


def _situ(x, *, dim, beta, linear_beta):
    from sgl_kernel_npu.operators.activation import situ_and_mul

    if dim not in (-1, x.ndim - 1):
        raise ValueError("SiTU expects contiguous gate/up along the last dimension")
    return situ_and_mul(x, beta=beta, linear_beta=linear_beta)


@lru_cache(None)
def get_telechat_op(name):
    """Resolve once, outside graph capture. Do not mask failures at launch."""
    try:
        import torch_npu
    except ImportError:
        return None

    native = getattr(torch_npu, name, None) or getattr(torch.ops.npu, name, None)
    if native is not None:
        return native
    if name == "npu_situ_glu":
        try:
            from sgl_kernel_npu.operators.activation import situ_and_mul  # noqa: F401
        except ImportError:
            return None
        return _situ

    # Private MindFormers kernels are not part of stock torch_npu. Use the
    # local inference epilogue after the FP32 projection on four streams.
    try:
        from .telechat_triton import hc_head, hc_pre
    except ImportError:
        return None
    return {
        "npu_mhc_pre_cmhc": hc_pre,
        "npu_mhc_pre_clamp_sinkhorn": hc_pre,
        "npu_mhc_pre_sinkhorn": hc_pre,
        "npu_mhc_head": hc_head,
    }.get(name)
