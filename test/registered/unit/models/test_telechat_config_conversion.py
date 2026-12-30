"""Offline tests for the three TeleChat4 MindFormers configuration layouts."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import yaml

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts/convert_telechat_v4_config.py"
_CONVERTER = runpy.run_path(str(_SCRIPT))
convert_model = _CONVERTER["convert_model"]
convert_file = _CONVERTER["convert_file"]


def small_model(**changes):
    model = dict(
        model_type="telechat_v4",
        vocab_size=131072,
        hidden_size=2048,
        num_hidden_layers=28,
        num_attention_heads=16,
        q_lora_rank=512,
        kv_lora_rank=256,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=1024,
        n_routed_experts=64,
        num_experts_per_tok=4,
        num_nextn_predict_layers=0,
        first_k_dense_replace=2,
        hidden_act="fusedswiglu",
        moe_n_hash_layers=3,
        num_residual_streams=4,
        mhc_sinkhorn_iterations=20,
        enable_cmhc=True,
        cmhc_gamma=0.95,
        cmhc_gamma_num_layers=10,
        rotary_scaling_factor=8.0,
        mscale=1.0,
        mscale_all_dim=1.0,
        mtp_enable_hyper_connections=False,
    )
    model.update(changes)
    return model


class TestTeleChatConfigConversion(unittest.TestCase):
    def test_utf16_7b_and_exclusive_create(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input.yaml"
            output = Path(temp) / "model"
            model = small_model(scoring_func="sigmoid", intermediate_size=5632)
            source.write_text(
                yaml.safe_dump({"model": model, "training": {"batch": 8}}),
                encoding="utf-16",
            )
            with self.assertWarns(UserWarning) as seen:
                target = convert_file(source, output)
            messages = " ".join(str(w.message) for w in seen.warnings)
            self.assertIn("--ffn-hidden-size", messages)
            self.assertIn("--scoring-func", messages)
            self.assertEqual(target, output / "config.json")
            cfg = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(cfg["architectures"], ["TeleChatV4ForCausalLM"])
            self.assertEqual(cfg["model_type"], "telechat_v4")
            self.assertNotIn("training", cfg)
            self.assertEqual(cfg["intermediate_size"], 8192)
            self.assertEqual(cfg["moe_intermediate_size"], 512)
            self.assertEqual(cfg["moe_shared_expert_intermediate_size"], 1024)
            self.assertEqual(cfg["scoring_func"], "sqrtsoftplus")
            self.assertEqual(cfg["num_nextn_predict_layers"], 0)
            self.assertEqual(cfg["cmhc_gamma"], 0.95)
            self.assertEqual(cfg["hc_mult"], 4)
            self.assertEqual(cfg["hc_sinkhorn_iters"], 20)
            self.assertEqual(cfg["rope_scaling"]["factor"], 8.0)
            self.assertEqual(cfg["telechat_hidden_act"], "fusedswiglu")
            self.assertEqual(cfg["hidden_act"], "silu")
            self.assertEqual(cfg["swiglu_limit"], 10.0)
            self.assertEqual(
                list(range(cfg["first_k_dense_replace"], cfg["num_hash_layers"])), [2]
            )
            with self.assertRaises(FileExistsError):
                convert_file(
                    source, output, ffn_hidden_size=5632, scoring_func="sigmoid"
                )
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), cfg)

    def test_29b_cmhc_excludes_clamp_and_accepts_checkpoint_override(self):
        model = small_model(
            hidden_size=3584,
            num_hidden_layers=40,
            num_attention_heads=32,
            q_lora_rank=768,
            kv_lora_rank=512,
            v_head_dim=192,
            moe_intermediate_size=1024,
            num_nextn_predict_layers=1,
            use_fused_mhc=True,
            cmhc_gamma=2.0,
            cmhc_gamma_num_layers=2,
            hc_sinkhorn_clamp=[-30, 30],
        )
        with self.assertWarnsRegex(UserWarning, "hc_sinkhorn_clamp"):
            cfg = convert_model(model, ffn_hidden_size=9216, scoring_func="sigmoid")
        self.assertEqual(cfg["intermediate_size"], 9216)
        self.assertEqual(cfg["scoring_func"], "sigmoid")
        self.assertEqual(cfg["v_head_dim"], 192)
        self.assertEqual(cfg["head_dim"], 192)
        self.assertTrue(cfg["enable_hc_head"])
        self.assertTrue(cfg["enable_cmhc"])
        self.assertTrue(cfg["use_fused_mhc"])
        self.assertNotIn("hc_sinkhorn_clamp", cfg)
        self.assertFalse(cfg["mtp_enable_hyper_connections"])
        self.assertEqual(cfg["num_nextn_predict_layers"], 1)

    def test_61_layers_native_fields_and_yarn_defaults(self):
        model = small_model(
            hidden_size=7168,
            num_hidden_layers=61,
            num_attention_heads=128,
            q_lora_rank=1536,
            kv_lora_rank=512,
            n_routed_experts=384,
            num_experts_per_tok=8,
            first_k_dense_replace=0,
            num_hash_layers=3,
            moe_router_score_function="sigmoid",
            hidden_act="silu",
            hc_mult=4,
            hc_sinkhorn_iters=0,
            enable_hc_head=False,
            enable_cmhc=False,
            experimental_attention_variant="mla",
            num_nextn_predict_layers=1,
        )
        for key in (
            "moe_n_hash_layers",
            "mhc_sinkhorn_iterations",
            "num_residual_streams",
            "rotary_scaling_factor",
            "mscale",
            "mscale_all_dim",
            "mtp_enable_hyper_connections",
        ):
            del model[key]
        cfg = convert_model(model)
        self.assertEqual(cfg["scoring_func"], "sigmoid")
        self.assertEqual(cfg["hc_sinkhorn_iters"], 0)
        self.assertFalse(cfg["enable_hc_head"])
        self.assertFalse(cfg["mhc_megatron_compatibility"])
        self.assertTrue(cfg["mtp_enable_hyper_connections"])
        self.assertIsNone(cfg["swiglu_limit"])
        self.assertEqual(cfg["rope_scaling"]["factor"], 40.0)
        self.assertEqual(cfg["rope_scaling"]["mscale_all_dim"], 0.707)
        self.assertEqual(cfg["rope_scaling"]["original_max_position_embeddings"], 4096)
        self.assertEqual(cfg["num_hash_layers"], 3)

    def test_reject_conflicts_or_unimplemented_attention(self):
        for field in (
            {"hc_mult": 2},
            {"num_hash_layers": 4},
            {"experimental_attention_variant": "dsa"},
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                convert_model(small_model(**field))


if __name__ == "__main__":
    unittest.main()
