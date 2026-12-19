"""Flow-compatible INT4/BF16 packing and BF16 mask export regressions."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from ffn_bf16_quant import quantize, unpack, dequantize, bf16_proto, bf16_from_proto


class FfnBf16Tests(unittest.TestCase):
    def test_roundtrip_group128(self):
        torch.manual_seed(10)
        w = torch.randn(128, 64).bfloat16()
        packed, scale, recon, q = quantize(w)
        self.assertEqual(packed.shape, (128, 32))
        self.assertEqual(scale.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(unpack(packed), q))
        self.assertTrue(torch.equal(dequantize(packed, scale), recon))
        self.assertTrue(torch.equal(bf16_from_proto(bf16_proto('weight', w)), w))

    def test_zero_groups_and_invalid_shape(self):
        p, s, r, _ = quantize(torch.zeros(128, 64, dtype=torch.bfloat16))
        self.assertTrue((s == 1).all())
        self.assertEqual(int(r.float().abs().sum()), 0)
        for w in (torch.zeros(128, 64), torch.zeros(127, 64).bfloat16()):
            with self.assertRaises(ValueError):
                quantize(w)

    @unittest.skipUnless(torch.cuda.is_available(), 'BF16 conv requires CUDA')
    def test_attention_bf16_export_does_not_cast_bool_to_complex(self):
        import model_adapter
        from model import MultiHeadedAttentionSANM
        from precision import SafeAttention
        import onnx
        original = MultiHeadedAttentionSANM(2, 8, 8, 0., 3).eval().cuda().bfloat16()
        model = SafeAttention(original, residual_dtype=torch.bfloat16).eval()
        x = torch.randn(1, 7, 8, device='cuda', dtype=torch.bfloat16)
        mask = (torch.arange(7, device='cuda')[None, None, :] < 5)
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            y = model(x, mask)
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(y).all())
            path = Path(tmp) / 'attention.onnx'
            torch.onnx.export(model, (x, mask), str(path), opset_version=17)
            graph = onnx.load(str(path))
            onnx.checker.check_model(graph)
        bad = [n.name for n in graph.graph.node if n.op_type == 'Cast'
               and any(a.name == 'to' and a.i in (14, 15) for a in n.attribute)]
        self.assertEqual(bad, [])


if __name__ == '__main__':
    unittest.main()
