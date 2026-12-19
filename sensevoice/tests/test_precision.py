"""Precision-policy regression tests; no model files or CUDA required."""
import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from precision import PrecisionLinear, SafeAttention, apply_mixed_precision, load_precision_policy, apply_bfloat16


class PrecisionTests(unittest.TestCase):
    def test_bf16_retains_large_finite_value(self):
        value = torch.tensor([73000.], dtype=torch.float32)
        self.assertTrue(torch.isfinite(value.bfloat16()).all())
        self.assertFalse(torch.isfinite(value.half()).all())

    def test_bf16_policy_keeps_norm_fp32_and_dense_bf16(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
        policy = apply_bfloat16(model)
        self.assertEqual(model[0].weight.dtype, torch.bfloat16)
        self.assertEqual(model[1].weight.dtype, torch.float32)
        self.assertFalse(policy['quantized'])

    def test_deployment_policy_protects_sensitive_layers(self):
        policy = load_precision_policy()
        self.assertIn('encoder.encoders.48.feed_forward.w_2', policy['fp32_linears'])
        self.assertIn('ctc.ctc_lo', policy['fp32_linears'])
        self.assertEqual(policy['weight_quantization']['activation_dtype'], 'float16')

    def test_inventory_excludes_protected_layers(self):
        from model_adapter import linear_inventory
        wrapper = nn.Module()
        wrapper.model = nn.Module()
        wrapper.model.encoder = nn.Sequential(
            PrecisionLinear.from_linear(nn.Linear(128, 64), torch.float16),
            PrecisionLinear.from_linear(nn.Linear(128, 64), torch.float32))
        rows = linear_inventory(wrapper)
        self.assertTrue(rows[0]['awq_candidate'])
        self.assertFalse(rows[1]['awq_candidate'])

    def test_protected_dense_output_preserves_large_value(self):
        source = nn.Linear(1, 1, bias=False)
        source.weight.data.fill_(73000)
        protected = PrecisionLinear.from_linear(source, torch.float32)
        out = protected(torch.ones(1, 1, dtype=torch.float16))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(out.item()), 73000)
        self.assertFalse(torch.isfinite(out.half()).all())

    def test_allowlist_does_not_demote_protected_weight(self):
        model = nn.Module()
        model.encoder = nn.Sequential(nn.Linear(128, 64), nn.Linear(64, 32))
        model.ctc = nn.Sequential(nn.Linear(32, 8))
        policy = apply_mixed_precision(model, ['encoder.1'])
        self.assertEqual(model.encoder[0].weight.dtype, torch.float16)
        self.assertEqual(model.encoder[1].weight.dtype, torch.float32)
        self.assertEqual(model.ctc[0].weight.dtype, torch.float32)
        self.assertFalse(policy['quantized'])

    def test_unknown_protected_layer_is_error(self):
        with self.assertRaises(ValueError):
            apply_mixed_precision(nn.Sequential(nn.Linear(2, 2)), ['typo'])

    def test_safe_attention_matches_float_reference(self):
        from model import MultiHeadedAttentionSANM
        torch.manual_seed(42)
        original = MultiHeadedAttentionSANM(2, 8, 8, 0.0, 3).eval()
        safe = SafeAttention(original).eval()
        x = torch.randn(1, 7, 8)
        mask = (torch.arange(7)[None, None, :] < 5)
        with torch.no_grad():
            expected = original(x, mask)
            actual = safe(x, mask)
        torch.testing.assert_close(actual, expected)

    def test_decode_rejects_nonfinite_logits(self):
        from model_adapter import decode
        class Tokenizer:
            def decode(self, ids):
                return str(ids)
        with self.assertRaises(FloatingPointError):
            decode(torch.tensor([[[float('nan'), 0.]]]), torch.tensor([1]), Tokenizer())
        # Invalid padded frames do not affect decoding of the valid prefix.
        ids, _ = decode(torch.tensor([[[0., 1.], [float('inf'), 0.]]]),
                        torch.tensor([1]), Tokenizer())
        self.assertEqual(ids, [1])


if __name__ == '__main__':
    # Import model_adapter first so the repository root is explicit in sys.path.
    import model_adapter
    unittest.main()
