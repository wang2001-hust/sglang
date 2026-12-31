"""TeleChat4 PyNative residual mixing using PyTorch ops and the MHCState ABI."""

import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.telechat_npu import get_telechat_op

_EPS = 1e-6  # MindFormers SinkhornKnopp._EPS, independent of the RMS epsilon.


def _weight(*shape):
    return nn.Parameter(torch.empty(*shape, dtype=torch.float32), requires_grad=False)


def _model_dtype(config):
    # The unfused reference keeps residuals in FP32 even between BF16 sublayers.
    # Capture the model dtype at construction, not from the next residual.
    dtype = getattr(config, "compute_dtype", None)
    if dtype is None:
        return torch.get_default_dtype()
    if isinstance(dtype, torch.dtype):
        return dtype
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype]


def _clamp_bounds(value):
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("hc_sinkhorn_clamp requires two bounds")
        lo, hi = map(float, value)
    else:
        hi = abs(float(value))
        lo = -hi
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("hc_sinkhorn_clamp requires finite min < max")
    return lo, hi


class TeleChatHC(nn.Module):
    """One attention or FFN connection, with zero-based decoder layer IDs.

    Parameters use exported hc_fn / hc_scale / hc_base names. The first two
    groups have n gates each. The last group scores projected matrix entries
    (mHC) or all lexicographically ordered stream permutations (C-mHC).
    """

    def __init__(self, config, layer_id: int):
        super().__init__()
        self.n = n = getattr(
            config, "hc_mult", getattr(config, "num_residual_streams", 4)
        )
        self.hidden_size = config.hidden_size
        self.dtype = _model_dtype(config)
        self.norm_eps = getattr(
            config, "hc_eps", getattr(config, "mhc_layernorm_epsilon", _EPS)
        )
        self.iterations = getattr(
            config, "hc_sinkhorn_iters", getattr(config, "mhc_sinkhorn_iterations", 20)
        )
        self.cmhc = getattr(config, "enable_cmhc", False)
        self.megatron = getattr(config, "mhc_megatron_compatibility", False)
        self.tp8_reference = getattr(config, "telechat_tp8_reference", False)
        self.fused_precision = getattr(config, "use_fused_mhc", False) and not self.tp8_reference
        self.clamp = _clamp_bounds(getattr(config, "hc_sinkhorn_clamp", None))
        if self.cmhc and self.clamp is not None:
            raise ValueError("hc_sinkhorn_clamp is incompatible with enable_cmhc")
        if self.cmhc and self.megatron:
            raise ValueError(
                "mhc_megatron_compatibility is incompatible with enable_cmhc"
            )
        if n <= 0 or self.iterations < 0 or self.norm_eps <= 0:
            raise ValueError("Invalid stream count, Sinkhorn iterations or RMS epsilon")

        self.res_dim = math.factorial(n) if self.cmhc else n * n
        width = 2 * n + self.res_dim
        self.hc_fn = _weight(width, n * self.hidden_size)
        self.hc_scale = _weight(3)
        self.hc_base = _weight(width)
        if self.cmhc:
            # One small constant per module, never an extra checkpoint key.
            perms = list(itertools.permutations(range(n)))
            eye = torch.eye(n, dtype=torch.float32, device="cpu")
            basis = eye[torch.tensor(perms, device="cpu")].flatten(1)
            gamma = getattr(config, "cmhc_gamma", 1.0)
            if layer_id <= getattr(config, "cmhc_gamma_num_layers", 2) and gamma < 1:
                basis = gamma * basis + (1 - gamma) / n
            self.register_buffer("basis", basis.to(self.hc_fn.device), persistent=False)

    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        if self.clamp is not None:
            logits = logits.clamp(*self.clamp)
        if self.megatron and not self.fused_precision:
            matrix = (logits - logits.amax(dim=-1, keepdim=True)).exp()
            for _ in range(self.iterations):
                for axis in (-1, -2):
                    matrix = matrix / matrix.sum(axis, keepdim=True).clamp_min(_EPS)
            return matrix

        # In PyNative the first pass is unconditional, even when iterations=0.
        matrix = logits.softmax(dim=-1)
        # The fused clamp kernel drops the element-wise epsilon floor.
        if self.clamp is None or not self.fused_precision:
            matrix = matrix + _EPS
        matrix = matrix / (matrix.sum(-2, keepdim=True) + _EPS)
        for _ in range(self.iterations - 1):
            for axis in (-1, -2):
                matrix = matrix / (matrix.sum(axis, keepdim=True) + _EPS)
        return matrix

    def hc_pre(
        self,
        hidden_states: torch.Tensor,
        out_norm_weight: torch.Tensor | None,
        out_norm_eps: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Return [T,H], [T,n*n], [T,n], False. The boundary applies RMSNorm."""
        t, n = hidden_states.shape[0], self.n
        if t == 0:
            return (
                hidden_states.new_empty((0, self.hidden_size), dtype=self.dtype),
                hidden_states.new_empty((0, n * n), dtype=torch.float32),
                hidden_states.new_empty((0, n), dtype=torch.float32),
                False,
            )
        if self.fused_precision:
            hidden_states = hidden_states.to(self.dtype)
            if hidden_states.device.type == "npu" and n == 4:
                result = self._npu_pre(hidden_states)
                if result is not None:
                    return result
        flat = hidden_states.float()
        megatron_pre = self.megatron and not self.fused_precision
        if self.tp8_reference:
            import torch_npu

            # PyNative HyperConnectionModule normalizes the packed FP32 streams
            # with a unit gamma before the control projection.
            norm = torch_npu.npu_rms_norm(
                flat, flat.new_ones(flat.shape[-1]), epsilon=self.norm_eps
            )[0]
            projection = F.linear(norm, self.hc_fn.float())
        elif megatron_pre:
            rms = flat.norm(dim=-1, keepdim=True) / math.sqrt(n * self.hidden_size)
            projection = (
                F.linear(flat, self.hc_fn.float()) * (rms + self.norm_eps).reciprocal()
            )
        else:
            inv_rms = (flat.square().mean(-1, keepdim=True) + self.norm_eps).rsqrt()
            projection = F.linear(flat * inv_rms, self.hc_fn.float())

        scales = self.hc_scale.float()
        alpha = torch.cat(
            (
                scales[:1].expand(n),
                scales[1:2].expand(n),
                scales[2:].expand(self.res_dim),
            )
        )
        gates = projection * alpha + self.hc_base.float()
        pre, post, res = gates.split([n, n, self.res_dim], dim=-1)
        pre = pre.sigmoid()
        if not megatron_pre:
            pre = pre + _EPS
        post = 2 * post.sigmoid()
        if self.cmhc:
            res = res.softmax(dim=-1) @ self.basis.float()
        else:
            res = self._sinkhorn(res.reshape(t, n, n)).flatten(1)
        streams = flat.reshape(t, n, self.hidden_size)
        if megatron_pre:
            layer_input = (pre.unsqueeze(-1) * streams).sum(1)
        else:
            layer_input = torch.bmm(pre.unsqueeze(1), streams).squeeze(1)
        return layer_input.to(self.dtype), res, post, False

    def _npu_pre(self, flat):
        t, n = flat.shape[0], self.n
        kwargs = dict(hc_eps=_EPS, norm_eps=self.norm_eps)
        if self.cmhc:
            name = "npu_mhc_pre_cmhc"
            kwargs["perm_mats"] = self.basis.view(-1, n, n)
        else:
            kwargs.update(hc_mult=n, num_iters=self.iterations)
            if self.clamp is not None:
                name = "npu_mhc_pre_clamp_sinkhorn"
                kwargs.update(clamp_min=self.clamp[0], clamp_max=self.clamp[1])
            else:
                name = "npu_mhc_pre_sinkhorn"
        op = get_telechat_op(name)
        if op is None:
            return None
        y, post, res, *_ = op(
            flat.reshape(t, 1, n, self.hidden_size).contiguous(),
            self.hc_fn.float(),
            self.hc_scale.float(),
            self.hc_base.float(),
            **kwargs,
        )
        return (
            y.reshape(t, self.hidden_size),
            res.reshape(t, n * n),
            post.reshape(t, n),
            False,
        )

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        h_res: torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        """Write back R^T X + post * x. Megatron uses R X instead."""
        t, n = x.shape[0], self.n
        if t == 0:
            return residual.to(
                self.dtype if self.megatron or self.fused_precision else torch.float32
            )
        if self.fused_precision:
            residual = residual.to(self.dtype)
            x = x.to(self.dtype)
        matrix = h_res.reshape(t, n, n).float()
        if (
            self.fused_precision
            and x.device.type == "npu"
            and n == 4
            and self.dtype == torch.bfloat16
            and self.hidden_size % 256 == 0
        ):
            op = get_telechat_op("npu_mhc_post")
            if op is not None:
                # Ascend's native writeback already computes R^T X.
                if self.megatron:
                    matrix = matrix.transpose(1, 2)
                return op(
                    residual.reshape(t, n, self.hidden_size).contiguous(),
                    matrix.contiguous(),
                    x.contiguous(),
                    h_post.float().contiguous(),
                ).flatten(1)
        if not self.megatron:
            matrix = matrix.transpose(1, 2)
        streams = residual.reshape(t, n, self.hidden_size).float()
        mixed = torch.bmm(matrix, streams)
        out = mixed + h_post.float().unsqueeze(-1) * x.float().unsqueeze(1)
        if self.megatron or self.fused_precision:
            out = out.to(self.dtype)
        return out.flatten(1)


class TeleChatHCHead(nn.Module):
    """Learned stream reduction before the final RMSNorm, [T,n,H] to [T,H]."""

    def __init__(self, config):
        super().__init__()
        n = getattr(config, "hc_mult", getattr(config, "num_residual_streams", 4))
        self.dtype = _model_dtype(config)
        self.norm_eps = getattr(
            config, "hc_eps", getattr(config, "mhc_layernorm_epsilon", _EPS)
        )
        self.hc_fn = _weight(n, n * config.hidden_size)
        self.hc_base = _weight(n)
        self.hc_scale = _weight(1)
        self.fused = getattr(config, "use_fused_mhc_head", False) and not getattr(
            config, "telechat_tp8_reference", False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, x.shape[-1]), dtype=self.dtype)
        if self.fused and x.device.type == "npu" and x.shape[1] == 4:
            op = get_telechat_op("npu_mhc_head")
            if op is not None:
                result = op(
                    x.contiguous(),
                    self.hc_fn.float(),
                    self.hc_scale.float(),
                    self.hc_base.float(),
                    hc_eps=_EPS,
                    norm_eps=self.norm_eps,
                )
                if isinstance(result, tuple):
                    result = result[0]
                return result.reshape(x.shape[0], x.shape[-1]).to(self.dtype)
        streams = x.float()
        flat = streams.flatten(1)
        inv_rms = (flat.square().mean(-1, keepdim=True) + self.norm_eps).rsqrt()
        mixes = F.linear(flat, self.hc_fn.float()) * inv_rms
        weights = (
            mixes * self.hc_scale.float() + self.hc_base.float()
        ).sigmoid() + _EPS
        return (weights.unsqueeze(-1) * streams).sum(dim=1).to(self.dtype)
