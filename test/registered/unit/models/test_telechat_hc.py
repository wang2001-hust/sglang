"""CPU reference tests for TeleChat4 residual streams."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.telechat_hc import TeleChatHC, TeleChatHCHead
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _init(module):
    generator = torch.Generator().manual_seed(312)
    with torch.no_grad():
        for param in module.parameters():
            param.normal_(generator=generator)
    return module


class TestTeleChatHC(unittest.TestCase):
    def test_zero_iterations_and_asymmetric_writeback(self):
        # Main YAML: 4 streams, zero iterations. The initial row softmax and
        # column normalization still participate in the PyNative reference.
        cfg = SimpleNamespace(
            hidden_size=3, hc_mult=4, hc_sinkhorn_iters=0, hc_eps=0.05
        )
        hc = _init(TeleChatHC(cfg, 0))
        streams = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) / 9
        flat = streams.flatten(1)
        inp, matrix, post, fused = hc.hc_pre(flat, torch.ones(3), 1e-5)
        self.assertFalse(fused)
        self.assertEqual(hc.hc_fn.shape, (24, 12))
        self.assertEqual(matrix.shape, (2, 16))
        self.assertEqual(post.shape, (2, 4))
        normalized = flat / (flat.square().mean(1, True) + 0.05).sqrt()
        projected = normalized @ hc.hc_fn.T
        alpha = hc.hc_scale.repeat_interleave(torch.tensor([4, 4, 16]))
        a, b, r = (projected * alpha + hc.hc_base).split([4, 4, 16], -1)
        m = r.reshape(2, 4, 4).softmax(-1) + 1e-6
        m = m / (m.sum(1, True) + 1e-6)
        torch.testing.assert_close(matrix, m.flatten(1))
        torch.testing.assert_close(post, b.sigmoid() * 2)
        expected_in = ((a.sigmoid() + 1e-6).unsqueeze(-1) * streams).sum(1)
        torch.testing.assert_close(inp, expected_in)
        x = torch.tensor([[1.0, 2.0, -3.0], [-1.0, 4.0, 2.0]])
        expected = (
            torch.einsum("bij,bih->bjh", m, streams) + post[..., None] * x[:, None]
        )
        torch.testing.assert_close(
            hc.hc_post(x, flat, matrix, post), expected.flatten(1)
        )

    def test_cmhc_permutation_order_gamma_cutoff_and_checkpoint(self):
        cfg = SimpleNamespace(
            hidden_size=2,
            num_residual_streams=4,
            enable_cmhc=True,
            cmhc_gamma=0.95,
            cmhc_gamma_num_layers=10,
        )
        # A non-symmetric permutation makes the direction of mixing observable.
        perm = (2, 0, 3, 1)
        index = list(itertools.permutations(range(4))).index(perm)
        basis = torch.eye(4)[list(perm)]
        for layer_id, gamma in ((10, 0.95), (11, 1.0)):
            with self.subTest(layer_id=layer_id):
                hc = TeleChatHC(cfg, layer_id)
                self.assertEqual(set(hc.state_dict()), {"hc_fn", "hc_scale", "hc_base"})
                self.assertEqual(hc.hc_fn.shape, (32, 8))
                hc.hc_fn.zero_()
                hc.hc_scale.zero_()
                hc.hc_base.zero_()
                hc.hc_base[8 + index] = 100
                stream = torch.arange(8.0).reshape(1, 8)
                _, res, post, _ = hc.hc_pre(stream, None, None)
                expected = gamma * basis + (1 - gamma) / 4
                torch.testing.assert_close(res.reshape(4, 4), expected)
                out = hc.hc_post(torch.zeros(1, 2), stream, res, post)
                torch.testing.assert_close(
                    out.reshape(4, 2), expected.T @ stream.reshape(4, 2)
                )

    def test_cmhc_soft_mixture_and_fused_precision(self):
        # The 29B settings use gamma=2.0. Only gamma below one blends in
        # uniform mixing. A separate test covers the incompatible clamp key.
        cfg = SimpleNamespace(
            hidden_size=3,
            hc_mult=4,
            enable_cmhc=True,
            cmhc_gamma=2.0,
            use_fused_mhc=True,
            compute_dtype="bfloat16",
        )
        hc = _init(TeleChatHC(cfg, 0))
        hc.hc_scale.zero_()
        weights = hc.hc_base[8:].softmax(0)
        expected = sum(
            w * torch.eye(4)[list(perm)]
            for w, perm in zip(weights, itertools.permutations(range(4)))
        )
        flat = torch.arange(12.0).reshape(1, 12)
        inp, res, post, _ = hc.hc_pre(flat, None, None)
        torch.testing.assert_close(res.reshape(4, 4), expected)
        self.assertEqual(inp.dtype, torch.bfloat16)
        self.assertEqual(hc.hc_post(inp, flat, res, post).dtype, torch.bfloat16)

    def test_sinkhorn_clamp_and_repeated_normalization(self):
        cfg = SimpleNamespace(
            hidden_size=2,
            hc_mult=2,
            mhc_sinkhorn_iterations=3,
            hc_sinkhorn_clamp=[-2, 1],
        )
        hc = _init(TeleChatHC(cfg, 2))
        hc.hc_scale.zero_()
        hc.hc_base[4:] = torch.tensor([5.0, -5.0, 0.25, 0.5])
        _, matrix, _, _ = hc.hc_pre(torch.ones(1, 4), None, None)
        expected = torch.tensor([[1.0, -2.0], [0.25, 0.5]]).softmax(-1) + 1e-6
        for axis in (0, 1, 0, 1, 0):
            expected /= expected.sum(axis, keepdim=True) + 1e-6
        torch.testing.assert_close(matrix.reshape(2, 2), expected)

    def test_megatron_orientation_and_scalar_clamp(self):
        cfg = SimpleNamespace(
            hidden_size=2,
            hc_mult=2,
            hc_sinkhorn_iters=0,
            mhc_megatron_compatibility=True,
            hc_sinkhorn_clamp=1.0,
            hc_eps=0.2,
        )
        hc = _init(TeleChatHC(cfg, 0))
        flat = torch.tensor([[2.0, 3.0, -1.0, 4.0]])
        inp, matrix, post, _ = hc.hc_pre(flat, None, None)
        proj = (flat @ hc.hc_fn.T) / (flat.norm() / 2 + 0.2)
        pre = (proj[:, :2] * hc.hc_scale[0] + hc.hc_base[:2]).sigmoid()
        torch.testing.assert_close(inp, pre @ flat.reshape(2, 2))
        r = (proj[:, 4:] * hc.hc_scale[2] + hc.hc_base[4:]).reshape(2, 2).clamp(-1, 1)
        r = (r - r.amax(-1, True)).exp()
        torch.testing.assert_close(matrix.reshape(2, 2), r)
        actual = hc.hc_post(torch.zeros_like(inp), flat, matrix, post)
        torch.testing.assert_close(actual.reshape(2, 2), r @ flat.reshape(2, 2))

    def test_reject_conflicting_modes(self):
        cfg = SimpleNamespace(
            hidden_size=2, enable_cmhc=True, hc_sinkhorn_clamp=[-30, 30]
        )
        with self.assertRaisesRegex(ValueError, "hc_sinkhorn_clamp"):
            TeleChatHC(cfg, 0)
        cfg.hc_sinkhorn_clamp = None
        cfg.mhc_megatron_compatibility = True
        with self.assertRaisesRegex(ValueError, "mhc_megatron_compatibility"):
            TeleChatHC(cfg, 0)

    def test_bf16_activations_fp32_residual_and_empty_batch(self):
        cfg = SimpleNamespace(hidden_size=3, hc_mult=4, compute_dtype="bf16")
        hc = _init(TeleChatHC(cfg, 0))
        for tokens in (0, 2):
            flat = torch.ones(tokens, 12, dtype=torch.bfloat16)
            for _ in range(2):
                inp, matrix, post, _ = hc.hc_pre(flat, None, None)
                self.assertEqual(inp.shape, (tokens, 3))
                self.assertEqual(inp.dtype, torch.bfloat16)
                self.assertEqual(matrix.shape, (tokens, 16))
                self.assertEqual(post.shape, (tokens, 4))
                flat = hc.hc_post(inp, flat, matrix, post)
                self.assertEqual(flat.shape, (tokens, 12))
                self.assertEqual(flat.dtype, torch.float32)

    def test_learned_head(self):
        cfg = SimpleNamespace(hidden_size=2, hc_mult=4, mhc_layernorm_epsilon=0.1)
        head = _init(TeleChatHCHead(cfg))
        stream = torch.arange(24.0).reshape(3, 4, 2) / 8
        rms = (stream.square().mean((1, 2)) + 0.1).sqrt()
        gates = stream.flatten(1) @ head.hc_fn.T / rms[:, None]
        weights = (gates * head.hc_scale + head.hc_base).sigmoid() + 1e-6
        actual = head(stream)
        expected = torch.einsum("bn,bnh->bh", weights, stream)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(head(stream[:0]).shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
