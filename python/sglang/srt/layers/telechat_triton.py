"""Ascend inference kernels for four-stream TeleChat4 hyper-connections.

Keep the wide projection in GEMM. Fuse the RMS factor, gates, weighted
stream reduction, and residual mixing into a single vector kernel per read.
The head uses the same reduction without the post or residual outputs.
"""

import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hc_mix(
    X,
    Projection,
    Scale,
    Bias,
    Basis,
    Y,
    Post,
    Res,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    NORM_EPS: tl.constexpr,
    EPS: tl.constexpr,
    STEPS: tl.constexpr,
    CLAMP: tl.constexpr,
    LO: tl.constexpr,
    HI: tl.constexpr,
):
    row = tl.program_id(0)
    stream = tl.arange(0, 4)
    col = tl.arange(0, BLOCK)
    base = (row * 4 + stream[:, None]) * H
    squares = tl.full((4, BLOCK), 0.0, tl.float32)
    for i in range(tl.cdiv(H, BLOCK)):
        j = i * BLOCK + col
        data = tl.load(X + base + j[None, :], j[None, :] < H, 0.0).to(tl.float32)
        squares += data * data
    inv = tl.rsqrt(tl.sum(tl.sum(squares, 1), 0) / (4.0 * H) + NORM_EPS)
    p = Projection + row * WIDTH
    pre = (
        tl.sigmoid(tl.load(p + stream) * inv * tl.load(Scale) + tl.load(Bias + stream))
        + EPS
    )
    for i in range(tl.cdiv(H, BLOCK)):
        j = i * BLOCK + col
        data = tl.load(X + base + j[None, :], j[None, :] < H, 0.0).to(tl.float32)
        tl.store(Y + row * H + j, tl.sum(pre[:, None] * data, 0), j < H)

    if WIDTH != 4:
        post = (
            tl.sigmoid(
                tl.load(p + 4 + stream) * inv * tl.load(Scale + 1)
                + tl.load(Bias + 4 + stream)
            )
            * 2.0
        )
        tl.store(Post + row * 4 + stream, post)
        if WIDTH == 32:
            # A four-stream permutation is one of 24, not 16 Sinkhorn logits.
            perm = tl.arange(0, 32)
            scores = tl.load(p + 8 + perm, perm < 24, 0.0) * inv * tl.load(Scale + 2)
            scores += tl.load(Bias + 8 + perm, perm < 24, 0.0)
            scores = tl.where(perm < 24, scores, -float("inf"))
            exp = tl.exp(scores - tl.max(scores, 0))
            prob = exp / tl.sum(exp, 0)
            entry = tl.arange(0, 16)
            matrices = tl.load(
                Basis + perm[:, None] * 16 + entry[None, :], perm[:, None] < 24, 0.0
            )
            tl.store(Res + row * 16 + entry, tl.sum(matrices * prob[:, None], 0))
        else:
            index = stream[:, None] * 4 + stream[None, :]
            logits = tl.load(p + 8 + index) * inv * tl.load(Scale + 2) + tl.load(
                Bias + 8 + index
            )
            if CLAMP:
                logits = tl.maximum(LO, tl.minimum(HI, logits))
            mat = tl.exp(logits - tl.max(logits, 1)[:, None])
            mat = mat / tl.sum(mat, 1)[:, None]
            if not CLAMP:
                mat += EPS
            mat = mat / (tl.sum(mat, 0)[None, :] + EPS)
            for _ in range(1, STEPS):
                mat = mat / (tl.sum(mat, 1)[:, None] + EPS)
                mat = mat / (tl.sum(mat, 0)[None, :] + EPS)
            tl.store(Res + row * 16 + index, mat)


def hc_pre(
    x,
    phi,
    alpha,
    bias,
    perm_mats=None,
    *,
    hc_mult=4,
    num_iters=20,
    hc_eps=1e-6,
    norm_eps=1e-6,
    clamp_min=None,
    clamp_max=None,
):
    if hc_mult != 4 or x.shape[-2] != 4:
        raise ValueError("TeleChat4 Triton HC requires four streams")
    h = x.shape[-1]
    tokens = x.numel() // (4 * h)
    width = phi.shape[0]
    if width not in (4, 24, 32) or (width == 32) != (perm_mats is not None):
        raise ValueError("Inconsistent HC projection and permutation basis")
    projection = F.linear(x.reshape(tokens, 4 * h).float(), phi)
    y = x.new_empty((tokens, h))
    post = res = None
    if width != 4:
        post = projection.new_empty((tokens, 4))
        res = projection.new_empty((tokens, 16))
    _hc_mix[(tokens,)](
        x,
        projection,
        alpha,
        bias,
        perm_mats,
        y,
        post,
        res,
        h,
        width,
        min(1024, triton.next_power_of_2(h)),
        norm_eps,
        hc_eps,
        max(num_iters, 1),
        clamp_min is not None,
        clamp_min or 0.0,
        clamp_max or 0.0,
    )
    return y, post, res


def hc_head(x, phi, alpha, bias, *, hc_eps=1e-6, norm_eps=1e-6):
    return hc_pre(x, phi, alpha, bias, hc_eps=hc_eps, norm_eps=norm_eps)[0]
