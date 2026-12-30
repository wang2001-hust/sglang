"""SiTU-GLU activation, layouts, and explicit 4K Xing4 1T export tests."""

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.telechat_v4 import TeleChatV4Config
from sglang.srt.layers import telechat_situ
from sglang.srt.model_loader.telechat_weights import iter_telechat_weights
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts/convert_telechat_v4_config.py"
_CONVERTER = runpy.run_path(str(_SCRIPT))


def _xing4():
    return dict(
        model_type="deepseek_v4",
        architectures=["DeepseekV4ForCausalLM"],
        vocab_size=131072,
        num_hidden_layers=61,
        hidden_size=7168,
        num_attention_heads=128,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=384,
        moe_intermediate_size=2048,
        num_experts_per_tok=8,
        hidden_act="situ",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=2.827,
        num_hash_layers=3,
        enable_cmhc=True,
        hc_mult=4,
        cmhc_gamma=0.97,
        cmhc_gamma_num_layers=6,
        num_nextn_predict_layers=1,
        max_position_embeddings=4096,
        rope_theta=10000,
        rope_parameters=dict(rope_type="default", rope_theta=10000, factor=1),
    )


class TestTeleChatSiTU(unittest.TestCase):
    def test_fp32_rope_is_explicit(self):
        convert = _CONVERTER["convert_xing4_1t"]
        self.assertNotIn("telechat_fp32_rope", convert(_xing4()))
        self.assertTrue(
            convert(dict(_xing4(), telechat_fp32_rope=True))["telechat_fp32_rope"]
        )
        with self.assertRaisesRegex(ValueError, "boolean"):
            convert(dict(_xing4(), telechat_fp32_rope="false"))

    def test_rotary_fp32_table_and_adjacent_lanes(self):
        from sglang.srt.layers.telechat_rope import TeleChatRotary

        cfg = SimpleNamespace(
            rope_parameters={"rope_theta": 10000, "rope_type": "default"},
            max_position_embeddings=4096,
            qk_rope_head_dim=64,
            rope_interleave=True,
        )
        op = TeleChatRotary(cfg)
        with self.assertRaisesRegex(ValueError, "SGLANG_NPU_USE_MLAPO=0"):
            TeleChatRotary(cfg, mlapo=True)
        self.assertFalse(op.state_dict())
        ids = torch.tensor([0, 1, 4095, 17])
        x = torch.linspace(-3, 2, 4 * 3 * 64).reshape(4, 3, 64).bfloat16()
        q, k = op(ids, x, x[:, :1])
        angle = torch.outer(ids.float(), 1.0 / (10000.0 ** (torch.arange(32) / 32)))
        table = torch.polar(torch.ones_like(angle), angle)
        z = torch.view_as_complex(x.float().view(4, 3, 32, 2))
        ref = torch.view_as_real(z * table[:, None]).flatten(-2).bfloat16()
        torch.testing.assert_close(q, ref, rtol=0, atol=0)
        torch.testing.assert_close(k, ref[:, :1], rtol=0, atol=0)
        cfg.rope_parameters["factor"] = 2
        with self.assertRaises(ValueError):
            TeleChatRotary(cfg)

    def test_xing4_requires_explicit_opt_in(self):
        model = _xing4()
        with self.assertRaises(ValueError):
            _CONVERTER["convert_model"](model)
        convert = _CONVERTER["convert_xing4_1t"]
        for changes in (
            {"compress_ratios": [0, 4, 128]},
            {"rope_parameters": dict(rope_type="yarn", factor=40)},
            {"hc_sinkhorn_clamp": [-30, 30]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                convert(dict(model, **changes))
        cfg = convert(model)
        self.assertNotIn("rope_scaling", cfg)
        self.assertEqual(cfg["rope_parameters"], model["rope_parameters"])
        config = TeleChatV4Config.from_dict(cfg)
        self.assertEqual(config.architectures, ["TeleChatV4ForCausalLM"])
        self.assertEqual(config.experimental_attention_variant, "mla")
        self.assertEqual(config.rope_parameters["rope_type"], "default")
        self.assertEqual(config.rope_parameters["rope_theta"], 10000)
        self.assertEqual(config.scoring_func, "sigmoid")
        self.assertEqual(config.routed_scaling_factor, 2.827)
        self.assertEqual(config.num_hash_layers, 3)
        self.assertEqual(config.first_k_dense_replace, 0)
        self.assertEqual(config.cmhc_gamma, 0.97)
        self.assertEqual(config.cmhc_gamma_num_layers, 6)
        self.assertEqual(config.num_nextn_predict_layers, 1)
        self.assertTrue(config.enable_hc_head)
        self.assertTrue(config.use_fused_mhc_head)
        self.assertTrue(config.use_fused_mhc)
        self.assertTrue(config.use_fused_situ_glu)
        self.assertEqual(config.hidden_act, "situ")
        self.assertIsNone(config.swiglu_limit)

    def test_beta_validation_and_disabled_defaults(self):
        model = dict(_xing4(), model_type="telechat_v4")
        cfg = _CONVERTER["convert_model"](model, scoring_func="sigmoid")
        self.assertFalse(cfg["use_fused_situ_glu"])
        self.assertEqual(cfg["activation_situ_beta"], 4.0)
        self.assertEqual(cfg["activation_situ_linear_beta"], 25.0)
        for key in ("activation_situ_beta", "activation_situ_linear_beta"):
            for invalid in (0.0, -1, float("nan"), float("inf")):
                with self.subTest(key=key, invalid=invalid):
                    with self.assertRaises(ValueError):
                        TeleChatV4Config(hidden_act="situ", **{key: invalid})
                    with self.assertRaises(ValueError):
                        _CONVERTER["convert_xing4_1t"](dict(_xing4(), **{key: invalid}))

    def test_fp32_computation_and_moe_arguments(self):
        config = TeleChatV4Config(
            telechat_hidden_act="situ",
            activation_situ_beta=1.5,
            activation_situ_linear_beta=7.0,
            use_fused_situ_glu=True,
        )
        fn = telechat_situ.SiTUGLU.from_config(config)
        self.assertEqual(
            fn.moe_kwargs(),
            dict(
                activation="situ",
                gemm1_alpha=1.5,
                gemm1_clamp_limit=7.0,
                use_fused_situ_glu=True,
            ),
        )
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            gate = torch.tensor([-30.0, -1.25, 0.0, 0.75, 32.0], dtype=dtype)
            up = torch.tensor([-2.5, 5.0, 33.0, 90.0, -128.0], dtype=dtype)
            x = torch.cat((gate, up)).expand(2, 3, 10)
            y = fn(x)
            expected = (
                1.5 * torch.tanh(gate.float() / 1.5) * torch.sigmoid(gate.float())
            ) * (7.0 * torch.tanh(up.float() / 7.0))
            torch.testing.assert_close(y, expected.to(dtype).expand(2, 3, 5))
            self.assertEqual(fn(x[:, :0]).shape, (2, 0, 5))
        with self.assertRaises(ValueError):
            fn(torch.randn(2, 7))

    def test_npu_call_flattens_only_leading_dimensions(self):
        raw = torch.randn(2, 3, 16)
        x = Mock(device=SimpleNamespace(type="npu"), shape=raw.shape)
        x.contiguous.return_value = raw

        def fused(flat, *, dim, beta, linear_beta):
            self.assertEqual(flat.shape, (6, 16))
            self.assertEqual((dim, beta, linear_beta), (-1, 2.5, 8.0))
            return telechat_situ.situ_glu(flat, beta, linear_beta)

        kernel = Mock(side_effect=fused)
        with patch.object(telechat_situ, "_npu_situ_glu", return_value=kernel):
            actual = telechat_situ.situ_glu(x, 2.5, 8.0, True)
        kernel.assert_called_once()
        torch.testing.assert_close(actual, telechat_situ.situ_glu(raw, 2.5, 8.0))

    def test_contiguous_fc1_layout_for_all_experts(self):
        config = TeleChatV4Config(
            hidden_act="situ",
            hidden_size=3,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=4,
        )
        w = torch.arange(24).view(8, 3)
        prefix = "model.layers.0.mlp."
        weights = [
            (prefix + "linear_fc1.weight", w),
            (prefix + "shared_experts.linear_fc1.weight", w + 1),
            (prefix + "experts.weight1", torch.stack((w.T, w.T + 2))),
        ]
        mapped = dict(iter_telechat_weights(weights, config))
        for key, offset in (("", 0), ("shared_experts.", 1), ("experts.1.", 2)):
            gate = mapped[prefix + key + "gate_proj.weight"]
            up = mapped[prefix + key + "up_proj.weight"]
            self.assertTrue(torch.equal(gate, w[:4] + offset))
            self.assertTrue(torch.equal(up, w[4:] + offset))


if __name__ == "__main__":
    unittest.main()
