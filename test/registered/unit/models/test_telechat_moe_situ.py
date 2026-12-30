"""Check the Ascend routed SiTU-GLU contract using CPU tensors."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.moe.activation import NPUSituGLU
from sglang.srt.hardware_backend.npu.moe.mega_moe import _activation_args
from sglang.srt.layers.telechat_situ import SiTUGLU, situ_glu
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTeleChatMoESiTU(unittest.TestCase):
    def test_runner_all_gather_keeps_group_metadata(self):
        from sglang.srt.hardware_backend.npu.moe import activation
        from sglang.srt.layers.moe.moe_runner import ascend

        # Identity projections expose the actual runner activation. The small
        # parameter-sensitive fixture distinguishes gate/up reversal, SiLU,
        # and silently substituting the default soft caps.
        kernel = SimpleNamespace(apply=lambda _, x, *args, **kwargs: x)
        layer = SimpleNamespace(w13_kernel=kernel, w2_kernel=kernel)
        counts = torch.tensor([1, 0, 2])
        valid = torch.arange(3)[None, :] < counts[:, None]
        x = torch.full((3, 3, 2), float("nan"))
        x[valid] = torch.tensor([8.0, -40.0])
        backend = SimpleNamespace(is_none=lambda: False)
        for b1, b2, value in ((4.0, 25.0, -88.821594), (2.5, 13.0, -32.243968)):
            cfg = ascend.MoeRunnerConfig(
                layer=layer,
                use_tp_all_gather_activation=True,
                **SiTUGLU(b1, b2, False).moe_kwargs(),
            )
            with (
                patch.object(ascend, "get_moe_a2a_backend", return_value=backend),
                patch.object(ascend, "is_npu_arch35", return_value=True),
            ):
                runner = ascend.AscendRunnerCore(cfg)
            self.assertIsInstance(
                runner.activation, activation.AllGatherActivationWrapper
            )
            with self.assertRaisesRegex(ValueError, "expert group metadata"):
                runner.activation.inner._apply_activation(x)
            expected = torch.zeros(3, 3, 2)
            expected[valid] = value
            for group_type, groups in ((1, counts), (0, counts.cumsum(0))):
                inputs = ascend.AscendRunnerInput(x, None, groups, group_type)
                with (
                    patch.object(
                        activation,
                        "get_parallel",
                        return_value=SimpleNamespace(tp_size=2),
                    ),
                    patch.object(
                        activation,
                        "tensor_model_parallel_all_gather",
                        side_effect=lambda t, dim: torch.cat([t, t], dim=dim),
                    ) as gather,
                ):
                    actual = runner.run(inputs, quant_info=None, running_state={})
                gather.assert_called_once()
                torch.testing.assert_close(actual.hidden_states, expected)

    def test_shared_ffn_uses_situ_not_swiglu(self):
        from sglang.srt.configs.telechat_v4 import TeleChatV4Config
        from sglang.srt.models import deepseek_v2

        # Exercise the real MLP constructor and forward, substituting only
        # the two TP projections with CPU linear maps of known weights.
        gate_up = torch.tensor([[8.0, -40.0]])
        for b1, b2, value in ((4.0, 25.0, -88.821594), (2.5, 13.0, -32.243968)):
            cfg = TeleChatV4Config(
                hidden_act="situ",
                activation_situ_beta=b1,
                activation_situ_linear_beta=b2,
            )
            with (
                patch.object(
                    deepseek_v2,
                    "MergedColumnParallelLinear",
                    return_value=lambda x: (x @ gate_up, None),
                ),
                patch.object(
                    deepseek_v2, "RowParallelLinear", return_value=lambda x: (x, None)
                ),
            ):
                ffn = deepseek_v2.DeepseekV2MLP(
                    hidden_size=1,
                    intermediate_size=1,
                    hidden_act=cfg.hidden_act,
                    prefix="mlp.shared_experts",
                    swiglu_limit=10.0,
                    allow_fused_down=True,
                    situ=SiTUGLU.from_config(cfg),
                )
            self.assertFalse(ffn.allow_fused_down)
            self.assertIsNone(ffn.swiglu_limit)
            torch.testing.assert_close(ffn(torch.ones(1, 1)), torch.tensor([[value]]))

    def test_shared_and_routed_parameters(self):
        for fused in (False, True):
            shared = SiTUGLU(2.5, 13.0, fused)
            cfg = SimpleNamespace(**shared.moe_kwargs())
            self.assertEqual(
                _activation_args(cfg),
                {
                    "activation": "situglu",
                    "activation_params": {"beta": 2.5, "linear_beta": 13.0},
                },
            )
            act = NPUSituGLU(
                beta=cfg.gemm1_alpha,
                linear_beta=cfg.gemm1_clamp_limit,
                use_fused=cfg.use_fused_situ_glu,
                need_quant=False,
                padded=False,
            )
            for rows in (0, 5):
                x = torch.arange(rows * 32, dtype=torch.bfloat16).reshape(rows, 32)
                expected = shared(x)
                with patch(
                    "sglang.srt.layers.telechat_situ.situ_glu", wraps=situ_glu
                ) as op:
                    out, scale = act._apply_activation(x)
                    op.assert_called_once_with(x, 2.5, 13.0, fused)
                self.assertIsNone(scale)
                torch.testing.assert_close(out, expected)

    def test_padded_groups_and_int8_scales(self):
        # Expert 1 has no rows. Invalid GMM1 output contains stale NaNs.
        counts = torch.tensor([1, 0, 2])
        for expert_major in (False, True):
            if expert_major:
                valid = torch.arange(3)[None, :] < counts[:, None]
            else:
                valid = torch.arange(9) < counts.sum()
            x = torch.linspace(-17, 17, 9 * 32).view(*valid.shape, 32)
            x[~valid] = float("nan")
            expected = torch.zeros(*valid.shape, 16)
            expected[valid] = situ_glu(x[valid])
            for group_type, groups in ((1, counts), (0, counts.cumsum(0))):
                for quant in (False, True):
                    act = NPUSituGLU(
                        beta=4.0,
                        linear_beta=25.0,
                        use_fused=False,
                        need_quant=quant,
                        padded=True,
                    )
                    out, scale = act._apply_activation(x, groups, group_type)
                    if quant:
                        self.assertEqual(out.dtype, torch.int8)
                        expected_scale = (expected.abs().amax(-1) / 127).clamp_min(
                            1e-30
                        )
                        torch.testing.assert_close(scale, expected_scale)
                        error = (out.float() * scale.unsqueeze(-1) - expected).abs()
                        self.assertTrue((error.amax(-1) <= scale * 0.501).all())
                    else:
                        self.assertIsNone(scale)
                        torch.testing.assert_close(out, expected)


if __name__ == "__main__":
    unittest.main()
