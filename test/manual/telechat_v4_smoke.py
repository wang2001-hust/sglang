"""Manual Ascend smoke test on a scaled TeleChat4 checkpoint, no external weights.

Pass --config pointing at config.json from convert_telechat_v4_config.py.
Use --mtp for the matching draft layer. Confirm the same greedy tokens for
a given recipe with and without MTP. This is not a model accuracy benchmark.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file


def build(config_path, ck, mtp):
    c = json.loads(config_path.read_text(encoding="utf-8"))
    if mtp and c["num_nextn_predict_layers"] != 1:
        raise ValueError("The source config must describe one draft layer")
    # Keep head widths, latent KV rank, hash cutoff and residual configuration.
    kv, v = c["kv_lora_rank"], c["v_head_dim"]
    h, q, nh, vocab = 512, 256, 4, 1024
    c.update(
        hidden_size=h,
        intermediate_size=768,
        vocab_size=vocab,
        num_attention_heads=nh,
        num_key_value_heads=nh,
        num_hidden_layers=4,
        n_routed_experts=8,
        num_experts_per_tok=2,
        num_hash_layers=3,
        first_k_dense_replace=c["first_k_dense_replace"],
        moe_intermediate_size=256,
        moe_shared_expert_intermediate_size=512,
        q_lora_rank=q,
        num_nextn_predict_layers=int(mtp),
        n_group=1,
        topk_group=1,
    )
    (ck / "config.json").write_text(json.dumps(c))
    torch.manual_seed(123)
    torch.set_num_threads(2)
    d = {}

    def add(k, *shape, fp=False):
        w = torch.randn(shape) * 0.02 if len(shape) > 1 or fp else torch.ones(shape)
        d[k] = w if fp else w.bfloat16()

    add("embed.weight", vocab, h)
    add("head.weight", vocab, h)
    add("norm.weight", h)
    if c["enable_hc_head"]:
        add("hc_head_fn", 4, 4 * h, fp=True)
        add("hc_head_scale", 1, fp=True)
        add("hc_head_base", 4, fp=True)
    for i in range(4):
        p = f"layers.{i}."
        width = 32 if c["enable_cmhc"] else 24
        for name in ["attn", "ffn"]:
            add(p + name + "_norm.weight", h)
            add(p + "hc_" + name + "_fn", width, 4 * h, fp=True)
            add(p + "hc_" + name + "_scale", 3, fp=True)
            add(p + "hc_" + name + "_base", width, fp=True)
        a = p + "attn."
        add(a + "fused_qkv_a_proj.weight", q + kv + 64, h)
        add(a + "q_norm.weight", q)
        add(a + "kv_a_layernorm.weight", kv)
        add(a + "q_b_proj.weight", nh * 192, q)
        add(a + "kv_b_proj.weight", nh * (128 + v), kv)
        add(a + "wo_b.weight", h, nh * v)
        f = p + "ffn."

        def mlp(name, n):
            add(f + name + "w1.weight", n, h)
            add(f + name + "w3.weight", n, h)
            add(f + name + "w2.weight", h, n)

        if i < c["first_k_dense_replace"]:
            mlp("", 768)
        else:
            add(f + "gate.weight", 8, h, fp=True)
            if i < 3:
                d[f + "gate.tid2eid"] = (
                    torch.arange(vocab * 2, dtype=torch.int32).reshape(vocab, 2) % 8
                )
            else:
                add(f + "gate.bias", 8, fp=True)
            for j in range(8):
                mlp(f"experts.{j}.", 256)
            mlp("shared_experts.", 512)
    if mtp:
        # A regular routed block follows the embedding / hidden projection.
        for key, value in list(d.items()):
            if not key.startswith("layers.3."):
                continue
            name = key.removeprefix("layers.3.")
            if name.startswith("hc_") and not c["mtp_enable_hyper_connections"]:
                continue
            d["mtp.0." + name] = value.clone()
        for norm in ("enorm", "hnorm", "norm"):
            add("mtp.0." + norm + ".weight", h)
        add("mtp.0.eh_proj.weight", h, 2 * h)
        if c["mtp_enable_hyper_connections"] and c["enable_hc_head"]:
            for name in ("hc_head_fn", "hc_head_scale", "hc_head_base"):
                d["mtp.0." + name] = d[name].clone()
    save_file(d, str(ck / "model.safetensors"))


def run(path, mtp):
    import sglang as sgl

    extra = {}
    if mtp:
        extra.update(
            speculative_algorithm="EAGLE",
            speculative_num_steps=1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=2,
        )
    engine = sgl.Engine(
        model_path=str(path),
        skip_tokenizer_init=True,
        device="npu",
        tp_size=1,
        attention_backend="ascend",
        disable_cuda_graph=True,
        mem_fraction_static=0.15,
        context_length=256,
        max_total_tokens=1024,
        max_running_requests=4,
        log_level="info",
        random_seed=123,
        **extra,
    )
    try:
        resp = engine.generate(
            input_ids=[[1, 2, 3, 4], [1, 6, 7]],
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 3,
                "ignore_eos": True,
            },
            return_logprob=True,
        )
        assert len(resp) == 2
        for r in resp:
            assert len(r["output_ids"]) == 3
            scores = r["meta_info"]["output_token_logprobs"]
            assert len(scores) == 3 and all(math.isfinite(s[0]) for s in scores)
        print("RESULT", [r["output_ids"] for r in resp], flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mtp", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sglang-telechat4-") as directory:
        build(args.config, Path(directory), args.mtp)
        run(directory, args.mtp)
