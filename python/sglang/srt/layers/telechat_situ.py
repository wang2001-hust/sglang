"""TeleChat4 SiTU-GLU for a contiguous [gate | up] last dimension."""

import logging
from functools import lru_cache

import torch
from torch import nn

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _npu_situ_glu():
    from sglang.srt.layers.telechat_npu import get_telechat_op

    op = get_telechat_op("npu_situ_glu")
    if op is None:
        logger.warning("npu_situ_glu unavailable, using FP32 SiTU-GLU")
    return op


def situ_glu(
    x: torch.Tensor,
    beta: float = 4.0,
    linear_beta: float = 25.0,
    use_fused: bool = False,
) -> torch.Tensor:
    """Match the two independently capped branches in MindFormers SiTUGLU."""
    if x.shape[-1] % 2:
        raise ValueError("SiTU-GLU requires equally sized gate and up projections")
    if use_fused and x.device.type == "npu" and x.numel():
        op = _npu_situ_glu()
        if op is not None:
            # EP can hand us a padded [experts, rows, 2 * width] buffer.
            flat = x.contiguous().view(-1, x.shape[-1])
            result = op(flat, dim=-1, beta=beta, linear_beta=linear_beta)
            return result.view(*x.shape[:-1], x.shape[-1] // 2)

    gate, up = x.float().chunk(2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(x.dtype)


class SiTUGLU(nn.Module):
    """Use identical activation parameters for dense, shared and routed FFNs."""

    def __init__(self, beta: float, linear_beta: float, use_fused: bool):
        super().__init__()
        self.beta = float(beta)
        self.linear_beta = float(linear_beta)
        self.use_fused = use_fused

    @classmethod
    def from_config(cls, config):
        if config.hidden_act != "situ" or config.model_type != "telechat_v4":
            return None
        return cls(
            config.activation_situ_beta,
            config.activation_situ_linear_beta,
            config.use_fused_situ_glu,
        )

    def moe_kwargs(self):
        # Match SGLang's SiTU convention for the two GEMM1 soft caps.
        return dict(
            activation="situ",
            gemm1_alpha=self.beta,
            gemm1_clamp_limit=self.linear_beta,
            use_fused_situ_glu=self.use_fused,
        )

    def forward(self, x):
        return situ_glu(x, self.beta, self.linear_beta, self.use_fused)
