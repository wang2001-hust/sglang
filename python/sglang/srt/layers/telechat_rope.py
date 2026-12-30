"""PyNative precision for unscaled interleaved MLA RoPE on Ascend."""

import torch
from torch import nn


class TeleChatRotary(nn.Module):
    """Keep trig tables and rotation in FP32, preserving the SGLang KV layout."""

    def __init__(self, config, *, mlapo=False):
        super().__init__()
        if mlapo:
            raise ValueError(
                "telechat_fp32_rope requires SGLANG_NPU_USE_MLAPO=0. "
                "MLAPO owns both rotary embedding and KV cache writes."
            )
        rope = config.rope_parameters or {}
        if (
            rope.get("rope_type") != "default"
            or rope.get("factor", 1) != 1
            or not config.rope_interleave
        ):
            raise ValueError("telechat_fp32_rope requires unscaled adjacent-pair RoPE")
        dim = config.qk_rope_head_dim
        ranges = torch.arange(0, dim, 2, dtype=torch.float32)
        inv = 1.0 / (float(rope["rope_theta"]) ** (ranges / dim))
        pos = torch.arange(config.max_position_embeddings, dtype=torch.float32)
        phases = torch.outer(pos, inv)
        table = torch.cat((phases.cos(), phases.sin()), dim=-1)
        self.register_buffer("table", table, persistent=False)

    def forward(self, positions, q, k):
        phase = self.table.index_select(0, positions.reshape(-1)).unsqueeze(1)
        cos, sin = phase.chunk(2, dim=-1)

        def rotate(x):
            even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
            pair = torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
            return pair.flatten(-2).to(x.dtype)

        return rotate(q), rotate(k)
