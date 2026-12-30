"""CPU tests for the TeleChat-V4 model's SGLang integration."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.telechat_v4 import TeleChatV4Config
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.telechat_hc import TeleChatHCHead
from sglang.srt.models import telechat_v4 as telechat
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestTeleChatConfig(unittest.TestCase):
    def test_training_aliases(self):
        config = TeleChatV4Config.from_dict(
            {
                "architectures": "TeleChatV4ForCausalLM",
                "experimental_attention_variant": None,
                "moe_router_score_function": "sigmoid",
                "moe_n_hash_layers": 2,
                "num_residual_streams": 3,
                "mhc_sinkhorn_iterations": 0,
                "mhc_layernorm_epsilon": 2e-5,
                "rotary_interleaved": False,
                "hidden_act": "fusedswiglu",
                "n_group": 0,
                "topk_group": 0,
            }
        )
        self.assertEqual(config.architectures, ["TeleChatV4ForCausalLM"])
        self.assertEqual(config.scoring_func, "sigmoid")
        self.assertEqual(config.num_hash_layers, 2)
        self.assertEqual(config.hc_mult, 3)
        self.assertEqual(config.hc_sinkhorn_iters, 0)
        self.assertEqual(config.hc_eps, 2e-5)
        self.assertTrue(config.enable_hc_head)
        self.assertFalse(config.rope_interleave)
        self.assertEqual(config.telechat_hidden_act, "fusedswiglu")
        self.assertEqual(config.hidden_act, "silu")
        self.assertEqual((config.n_group, config.topk_group), (1, 1))

    def test_disabled_hc_and_incompatible_modes(self):
        config = TeleChatV4Config(enable_hyper_connections=False)
        self.assertEqual(config.hc_mult, 1)
        self.assertFalse(config.enable_hc_head)
        with self.assertRaises(ValueError):
            TeleChatV4Config(experimental_attention_variant="dsv4_hybrid")
        with self.assertRaises(ValueError):
            TeleChatV4Config(enable_cmhc=True, hc_sinkhorn_clamp=[-30, 30])


class TestTeleChatAscendMLA(unittest.TestCase):
    def test_expanded_latent_preserves_prefill_and_absorbed_decode(self):
        from sglang.srt.model_loader.telechat_weights import iter_telechat_weights

        generator = torch.Generator().manual_seed(23)

        def rand(*shape):
            return torch.randn(shape, generator=generator, dtype=torch.float64)

        rank, h, rope, q_rank = 256, 24, 64, 16
        cfg = SimpleNamespace(
            num_hidden_layers=1,
            q_lora_rank=q_rank,
            hidden_size=h,
            qk_rope_head_dim=rope,
            kv_lora_rank=512,
            telechat_checkpoint_kv_rank=rank,
        )
        a, gain, b = rand(q_rank + rank + rope, h), rand(rank), rand(48, rank)
        mapped = dict(
            iter_telechat_weights(
                [
                    ("layers.0.attn.fused_qkv_a_proj.weight", a),
                    ("layers.0.attn.kv_a_layernorm.weight", gain),
                    ("layers.0.attn.kv_b_proj.weight", b),
                ],
                cfg,
            )
        )
        prefix = "model.layers.0.self_attn."
        torch.testing.assert_close(mapped[prefix + "q_a_proj.weight"], a[:q_rank])
        x, q, q_rope = rand(7, h), rand(2, 24), rand(2, rope)

        def project(a, gain, b):
            latent, k_rope = (x @ a.T).split([gain.numel(), rope], dim=-1)
            latent = torch.nn.functional.rms_norm(latent, gain.shape, gain, 1e-6)
            k_up, v_up = b.chunk(2)
            scores = (q @ k_up) @ latent.T + q_rope @ k_rope.T
            decode = (scores.softmax(-1) @ latent) @ v_up.T
            return latent @ b.T, scores, decode

        expected = project(a[q_rank:], gain, b)
        actual = project(
            *(
                mapped[prefix + k + ".weight"]
                for k in ("kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj")
            )
        )
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


class TestTeleChatHashInput(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(needs_hash_ids=True)
        self.batch = SimpleNamespace(input_ids=torch.tensor([4, 7, 1]))

    def ids(self, local=None):
        return telechat.TeleChatV4Model._hash_input_ids(self.model, local, self.batch)

    def test_dense_stage_does_not_require_token_ids(self):
        self.model.needs_hash_ids = False
        self.batch.input_ids = None
        self.assertIsNone(self.ids())
        self.model.needs_hash_ids = True
        with self.assertRaisesRegex(ValueError, "token IDs"):
            self.ids()

    def test_local_fallback_and_global_ids(self):
        with patch.object(
            telechat, "get_parallel", return_value=SimpleNamespace(attn_dp_size=1)
        ):
            self.assertIs(self.ids(), self.batch.input_ids)
            local = torch.tensor([9, 6])
            self.assertIs(self.ids(local), local)
            self.batch.input_ids_global = torch.tensor([9, 6, 0, 1])
            self.assertIs(self.ids(local), self.batch.input_ids_global)

    def test_dp_gather_keeps_padding_and_does_not_overwrite_batch(self):
        def gather(target, local, batch):
            self.assertIs(batch, self.batch)
            self.assertEqual(target.shape, (6, 1))
            torch.testing.assert_close(local, batch.input_ids[:, None])
            target[:, 0] = torch.tensor([2, 3, 0, 4, 7, 1])
            local.zero_()

        with (
            patch.object(
                telechat, "get_parallel", return_value=SimpleNamespace(attn_dp_size=2)
            ),
            patch.object(telechat, "get_moe_a2a_backend") as backend,
            patch.object(telechat, "get_global_dp_buffer_len", return_value=6),
            patch.object(
                telechat, "dp_gather_replicate", side_effect=gather
            ) as gather_mock,
        ):
            backend.return_value.is_none.return_value = True
            torch.testing.assert_close(self.ids(), torch.tensor([2, 3, 0, 4, 7, 1]))
            torch.testing.assert_close(self.batch.input_ids, torch.tensor([4, 7, 1]))
            backend.return_value.is_none.return_value = False
            self.assertIs(self.ids(), self.batch.input_ids)
            gather_mock.assert_called_once()


class TestTeleChatLoad(unittest.TestCase):
    def setUp(self):
        self.required = {
            "model.layers.0.mlp.topk.tid2eid": torch.tensor([[0, 1]]),
            "model.layers.0.attn_hc.hc_fn": torch.ones(8, 6),
            "model.layers.0.attn_hc.hc_scale": torch.ones(3),
            "model.layers.0.attn_hc.hc_base": torch.ones(8),
            "model.hc_head.hc_fn": torch.ones(2, 6),
        }
        self.model = SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=2),
            named_parameters=lambda: iter(self.required.items()),
            do_load_weights=Mock(side_effect=dict),
        )
        self.weights = [
            ("layers.0.ffn.gate.tid2eid", torch.tensor([[0, 1]])),
            ("layers.0.hc_attn_fn", torch.ones(8, 6)),
            ("layers.0.hc_attn_scale", torch.ones(3)),
            ("layers.0.hc_attn_base", torch.ones(8)),
            ("hc_head_fn", torch.ones(2, 6)),
        ]

    def load(self, weights):
        telechat.TeleChatV4ForCausalLM.load_weights(self.model, iter(weights))

    def test_missing_on_first_load_is_retryable(self):
        for i, name in enumerate(self.required):
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as raised:
                    self.load(self.weights[:i] + self.weights[i + 1 :])
                self.assertIn(name, str(raised.exception))
                self.assertFalse(getattr(self.model, "_telechat_loaded", False))
        self.load(self.weights)
        self.assertTrue(self.model._telechat_loaded)

    def test_partial_reload_after_complete_load(self):
        self.load(self.weights)
        mapped = {}
        self.model.do_load_weights.side_effect = mapped.update
        update = torch.tensor([0.2, 0.3, 0.4])
        self.load([("layers.0.hc_attn_scale", update)])
        self.assertEqual(list(mapped), ["model.layers.0.attn_hc.hc_scale"])
        torch.testing.assert_close(mapped["model.layers.0.attn_hc.hc_scale"], update)


class TestTeleChatTerminalRead(unittest.TestCase):
    def setUp(self):
        self.batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False)
        )
        self.config = SimpleNamespace(
            hc_mult=2, hidden_size=3, rms_norm_eps=1e-5, compute_dtype="float32"
        )
        self.streams = torch.tensor(
            [
                [1.001, -1.35, 3.2, 1.006, 0.33, -2.65],
                [0.51, 4.05, -0.3, 1.1, -3.9, 1.0],
            ]
        )
        residual_batch.set_written(self.streams, self.batch)

    def final_norm(self, model):
        out = telechat.TeleChatV4Model._final_norm(model, self.streams, self.batch)
        self.assertIsNone(self.batch.residual_stream)
        return out

    def test_mean_then_rms_in_fp32_before_bf16_output(self):
        weight = torch.tensor([1.0, -0.25, 1.75], dtype=torch.bfloat16)
        model = SimpleNamespace(
            config=self.config, norm=SimpleNamespace(weight=weight), hc_head=None
        )
        mean = self.streams.reshape(2, 2, 3).mean(1)
        rms = (mean.square().mean(-1, keepdim=True) + self.config.rms_norm_eps).sqrt()
        expected = ((mean / rms) * weight.float()).to(weight.dtype)
        torch.testing.assert_close(self.final_norm(model), expected, atol=0, rtol=0)

    def test_learned_head_receives_uncontracted_stream_before_norm(self):
        head = TeleChatHCHead(self.config)
        head.hc_fn.zero_()
        head.hc_base.copy_(torch.tensor([-1.0, 0.4]))
        head.hc_scale.zero_()
        norm = Mock(side_effect=lambda x: x + 2)
        norm.weight = torch.ones(3)
        model = SimpleNamespace(config=self.config, norm=norm, hc_head=head)
        mixed = head(self.streams.reshape(2, 2, 3))
        torch.testing.assert_close(self.final_norm(model), mixed + 2)
        norm.assert_called_once()
        torch.testing.assert_close(norm.call_args.args[0], mixed)

    def test_idle_unwinds_empty_stream_without_a_norm_call(self):
        self.batch.forward_mode.is_idle = lambda: True
        self.streams = self.streams[:0]
        residual_batch.set_written(self.streams, self.batch)
        norm = Mock(weight=torch.ones(3, dtype=torch.bfloat16))
        model = SimpleNamespace(config=self.config, norm=norm, hc_head=Mock())
        out = self.final_norm(model)
        self.assertEqual(out.shape, (0, 3))
        self.assertEqual(out.dtype, torch.bfloat16)
        norm.assert_not_called()
        model.hc_head.assert_not_called()


if __name__ == "__main__":
    unittest.main()
