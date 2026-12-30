"""CPU coverage for TeleChat-V4 HF and merged MindFormers tensors."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_loader.telechat_weights import (
    iter_checked_telechat_weights,
    iter_telechat_weights,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestTeleChatWeights(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            num_hidden_layers=4,
            hidden_size=3,
            hidden_act="silu",
            telechat_hidden_act="fusedswiglu",
            q_lora_rank=2,
            kv_lora_rank=2,
            qk_rope_head_dim=1,
            qk_nope_head_dim=1,
            num_attention_heads=2,
            n_routed_experts=2,
            moe_intermediate_size=2,
        )

    def convert(self, items, **kwargs):
        return dict(iter_telechat_weights(items, self.config, **kwargs))

    def test_mixed_export_names(self):
        aliases = {
            "embed.weight": "model.embed_tokens.weight",
            "norm.weight": "model.norm.weight",
            "head.weight": "lm_head.weight",
            "hc_head_fn": "model.hc_head.hc_fn",
            "layers.0.attn_norm.weight": "model.layers.0.input_layernorm.weight",
            "layers.0.ffn_norm.weight": "model.layers.0.post_attention_layernorm.weight",
            "layers.0.hc_attn_fn": "model.layers.0.attn_hc.hc_fn",
            "layers.0.hc_ffn_base": "model.layers.0.ffn_hc.hc_base",
            "layers.0.hc_attn_scale": "model.layers.0.attn_hc.hc_scale",
            "layers.1.attn.wo_b.weight": "model.layers.1.self_attn.o_proj.weight",
            "layers.1.attn.q_norm.weight": "model.layers.1.self_attn.q_a_layernorm.weight",
            "model.layers.1.self_attn.q_proj.weight": "model.layers.1.self_attn.q_a_proj.weight",
            "layers.0.ffn.w1.weight": "model.layers.0.mlp.gate_proj.weight",
            "layers.2.ffn.gate.bias": "model.layers.2.mlp.gate.e_score_correction_bias",
            "layers.2.ffn.gate.tid2eid": "model.layers.2.mlp.topk.tid2eid",
            "layers.2.ffn.shared_experts.w3.weight": "model.layers.2.mlp.shared_experts.up_proj.weight",
            "layers.2.ffn.experts.1.w2.weight": "model.layers.2.mlp.experts.1.down_proj.weight",
            "layers.2.ffn.experts.1.w1.scale": "model.layers.2.mlp.experts.1.gate_proj.weight_scale_inv",
        }
        inputs = [(k, torch.tensor(i)) for i, k in enumerate(aliases)]
        output = self.convert(inputs)
        self.assertEqual(list(output), list(aliases.values()))
        for source, tensor in inputs:
            self.assertIs(output[aliases[source]], tensor)

    def test_fused_mla_variants_and_non_lora(self):
        w = torch.arange(15, dtype=torch.bfloat16).reshape(5, 3)
        prefix = "model.layers.1.self_attn."
        for key in (
            prefix + "fused_qkv_a_proj.weight",
            prefix + "fused_qkv_a_proj_with_mqa.weight",
            "decoder.layers.1.self_attention.linear_qkv.weight",
        ):
            with self.subTest(key=key):
                result = self.convert([(key, w)])
                torch.testing.assert_close(result[prefix + "q_a_proj.weight"], w[:2])
                torch.testing.assert_close(
                    result[prefix + "kv_a_proj_with_mqa.weight"], w[2:]
                )
        self.config.q_lora_rank = None
        w = torch.arange(21, dtype=torch.float32).reshape(7, 3)
        result = self.convert([(prefix + "fused_qkv_a_proj.weight", w)])
        torch.testing.assert_close(result[prefix + "q_proj.weight"], w[:4])
        torch.testing.assert_close(result[prefix + "kv_a_proj_with_mqa.weight"], w[4:])

    def test_dense_and_shared_fc1_layout(self):
        w = torch.arange(12).reshape(4, 3)
        for module in ("", "shared_experts."):
            for act in ("situ", "silu", "fusedswiglu"):
                with self.subTest(module=module, act=act):
                    self.config.telechat_hidden_act = act
                    key = f"decoder.layers.0.mlp.{module}linear_fc1.weight"
                    prefix = f"model.layers.0.mlp.{module}"
                    result = self.convert([(key, w)])
                    gate, up = (w[:2], w[2:]) if act == "situ" else (w[::2], w[1::2])
                    torch.testing.assert_close(
                        result[prefix + "gate_proj.weight"], gate
                    )
                    torch.testing.assert_close(result[prefix + "up_proj.weight"], up)

    def test_merged_experts_2d_and_3d(self):
        w1 = torch.arange(24).reshape(2, 3, 4)
        w2 = torch.arange(12).reshape(2, 2, 3)
        base = "decoder.layers.2.mlp.experts."
        for flatten in (False, True):
            weights = [
                (base + "weight1", w1.flatten(0, 1) if flatten else w1),
                (base + "weight2", w2.flatten(0, 1) if flatten else w2),
            ]
            result = self.convert(weights)
            self.assertEqual(len(result), 6)
            for i in range(2):
                prefix = f"model.layers.2.mlp.experts.{i}."
                for name, expected in (
                    ("gate_proj", w1[i, :, :2].T),
                    ("up_proj", w1[i, :, 2:].T),
                    ("down_proj", w2[i].T),
                ):
                    weight = result[prefix + name + ".weight"]
                    self.assertTrue(weight.is_contiguous())
                    torch.testing.assert_close(weight, expected)

    def test_native_hc_fragments_and_training_state(self):
        base = "decoder.layers.0.attn_hc."
        prefix = "model.layers.0.attn_hc."
        fn = torch.arange(24).reshape(6, 4)
        result = self.convert(
            [
                (base + "alpha_res", torch.tensor(3.0)),
                (base + "alpha_pre", torch.tensor([1.0])),
                (base + "bias_post", torch.tensor([2.0])),
                (base + "mapping_weight", fn),
                (base + "bias_res", torch.tensor([[3.0, 4.0]])),
                (base + "alpha_post", torch.tensor([[[[2.0]]]])),
                (base + "bias_pre", torch.tensor([1.0])),
                (base + "rms_weight", torch.ones(6)),
                ("decoder.hc_head.hc_fn.weight", fn),
                ("muon_m.decoder.layers.0.mlp.experts.weight1", fn),
                ("decoder.layers.0.mlp.tokens_per_expert", torch.zeros(2)),
            ]
        )
        self.assertEqual(len(result), 4)
        self.assertIs(result["model.hc_head.hc_fn"], fn)
        torch.testing.assert_close(result[prefix + "hc_fn"], fn.T)
        torch.testing.assert_close(result[prefix + "hc_scale"], torch.arange(1.0, 4.0))
        torch.testing.assert_close(result[prefix + "hc_base"], torch.arange(1.0, 5.0))

    def test_only_draft_or_backbone(self):
        e, h = torch.ones(3, 3), torch.zeros(3, 3)
        weights = [
            ("embed.weight", e),
            ("mtp.0.h_proj.weight", h),
            ("mtp.0.e_proj.weight", e),
            ("mtp.0.norm.weight", e),
            ("mtp.layers.0.transformer_layer.self_attention.linear_qb.weight", h),
        ]
        self.assertEqual(list(self.convert(weights)), ["model.embed_tokens.weight"])
        output = self.convert(weights, is_nextn=True)
        prefix = "model.layers.4."
        self.assertEqual(len(output), 3)
        self.assertIs(output[prefix + "shared_head.norm.weight"], e)
        self.assertIs(output[prefix + "self_attn.q_b_proj.weight"], h)
        torch.testing.assert_close(
            output[prefix + "eh_proj.weight"], torch.cat([e, h], 1)
        )

    def test_invalid_or_incomplete(self):
        for key, value in (
            ("decoder.layers.2.mlp.experts.weight1", torch.zeros(1, 3, 4)),
            ("decoder.layers.2.attn_hc.alpha_pre", torch.ones(1)),
            ("decoder.layers.2.attn_hc.rms_weight", torch.zeros(4)),
            ("layers.2.ffn.gate.tid2eid", torch.zeros(2, 2)),
            ("layers.1.attn.wo_a.weight", torch.ones(1)),
            ("layers.1.self_attn.fused_qkv_a_proj.weight", torch.ones(4, 3)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.convert([(key, value)])

    def test_streams_before_reading_next_tensor(self):
        def source():
            yield "head.weight", torch.ones(2)
            self.fail("read past requested tensor")

        it = iter_telechat_weights(source(), self.config)
        self.assertEqual(next(it)[0], "lm_head.weight")


class TestCheckedTeleChatWeights(unittest.TestCase):
    def setUp(self):
        self.params = {}
        self.model = SimpleNamespace(
            config=SimpleNamespace(
                num_hidden_layers=4,
                q_lora_rank=2,
                vocab_size=3,
                num_experts_per_tok=1,
                n_routed_experts=2,
            ),
            named_parameters=lambda: iter(self.params.items()),
        )
        self.tensor = torch.ones(1, dtype=torch.bfloat16)

    def load(self, names, **kwargs):
        weights = ((k, self.params.get(k, self.tensor)) for k in names)
        return dict(iter_checked_telechat_weights(self.model, weights, **kwargs))

    def test_local_pp_layer_and_incremental_load(self):
        self.model.model = SimpleNamespace(start_layer=1, end_layer=2)
        prefix = "model.layers.1."
        self.params = dict.fromkeys(
            [
                prefix + "self_attn.fused_qkv_a_proj_with_mqa.weight",
                prefix + "mlp.gate_up_proj.weight",
                prefix + "input_layernorm.weight",
            ],
            self.tensor,
        )
        keys = [
            prefix + "self_attn.q_a_proj.weight",
            prefix + "self_attn.kv_a_proj_with_mqa.weight",
            prefix + "mlp.gate_proj.weight",
            prefix + "mlp.up_proj.weight",
            prefix + "input_layernorm.weight",
        ]
        for k in keys:
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, k):
                self.load([x for x in keys if x != k])
        result = self.load(keys + ["layers.0.ffn.gate.bias"])
        self.assertEqual(list(result), keys)
        self.model._telechat_loaded = True
        self.assertEqual(list(self.load(keys[:1])), keys[:1])

    def test_gate_bias_and_hash_are_exclusive(self):
        gate = "model.layers.1.mlp.gate.weight"
        table = "model.layers.1.mlp.topk.tid2eid"
        bias = "model.layers.2.mlp.gate.e_score_correction_bias"
        self.params = {
            gate: self.tensor,
            table: torch.tensor([[1], [0], [1]], dtype=torch.int32),
            bias: torch.zeros(2),
        }
        self.load(self.params)
        for k in self.params:
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, k):
                self.load([x for x in self.params if x != k])
        with self.assertRaisesRegex(ValueError, "Unexpected.*routing"):
            self.load([*self.params, "layers.1.ffn.gate.bias"])
        self.model._telechat_loaded = True
        for ids in ([[0, 1, 1]], [[0], [1], [2]], [[-1], [0], [1]]):
            self.params[table] = torch.tensor(ids)
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, table):
                self.load([table])

    def test_fused_shared_experts(self):
        self.model.num_fused_shared_experts = 1
        prefix = "model.layers.2.mlp."
        self.params = {
            prefix + "experts.w13_weight": self.tensor,
            prefix + "experts.w2_weight": self.tensor,
        }
        keys = [
            f"{prefix}{module}.{proj}_proj.weight"
            for module in ("experts.0", "experts.1", "shared_experts")
            for proj in ("gate", "up", "down")
        ]
        self.assertEqual(list(self.load(keys)), keys)
        for k in keys:
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, k):
                self.load([x for x in keys if x != k])
        packed = [
            (prefix + "experts.gate_up_proj", torch.ones(3, 4, 3)),
            (prefix + "experts.down_proj", torch.ones(3, 3, 2)),
        ]
        self.assertEqual(
            len(list(iter_checked_telechat_weights(self.model, packed))), 2
        )

    def test_nextn_requires_projection_and_layer_but_shares_embedding(self):
        self.params = dict.fromkeys(
            (
                "model.embed_tokens.weight",
                "lm_head.weight",
                "model.enorm.weight",
                "model.hnorm.weight",
                "model.eh_proj.weight",
                "model.shared_head.norm.weight",
                "model.decoder.mlp.gate.e_score_correction_bias",
            ),
            self.tensor,
        )
        keys = [
            "mtp.0.enorm.weight",
            "mtp.0.hnorm.weight",
            "mtp.layers.0.eh_proj.weight",
            "mtp.0.norm.weight",
            "mtp.0.ffn.gate.bias",
        ]
        self.assertEqual(len(self.load(keys, is_nextn=True)), len(keys))
        with self.assertRaisesRegex(ValueError, "eh_proj"):
            self.load([], is_nextn=True)
        with self.assertRaisesRegex(ValueError, "e_score_correction_bias"):
            self.load(keys[:-1], is_nextn=True)
        with self.assertRaisesRegex(ValueError, "NextN"):
            self.load(keys + ["mtp.0.hc_attn_scale"], is_nextn=True)
        self.model.config.mtp_enable_hyper_connections = True
        self.params["model.decoder.attn_hc.hc_scale"] = self.tensor
        with self.assertRaisesRegex(ValueError, "attn_hc.hc_scale"):
            self.load(keys, is_nextn=True)
        self.assertEqual(
            len(self.load(keys + ["mtp.0.hc_attn_scale"], is_nextn=True)), len(keys) + 1
        )
        with self.assertRaisesRegex(ValueError, "NextN"):
            list(
                iter_checked_telechat_weights(
                    self.model,
                    [("mtp.0.ffn.gate.tid2eid", torch.zeros(3, 1, dtype=torch.int32))],
                    is_nextn=True,
                )
            )

    def test_quantized_backend_owns_non_hc_projections(self):
        self.model.quant_config = object()
        key = "model.layers.1.ffn_hc.hc_scale"
        self.params = {
            "model.layers.1.mlp.gate_up_proj.weight": self.tensor,
            key: torch.ones(3),
        }
        self.load([key])
        with self.assertRaisesRegex(ValueError, key):
            self.load([])


if __name__ == "__main__":
    unittest.main()
