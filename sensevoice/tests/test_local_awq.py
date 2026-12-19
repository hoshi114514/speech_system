"""Independent AWQ packing/search tests; no third-party quantization packages."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from local_awq import (ActivationCollector, PackedInt4Linear, dequantize,
                       group_quantize, pack_int4, search_awq, unpack_int4)


class LocalAwqTests(unittest.TestCase):
    def test_all_signed_nibbles_roundtrip(self):
        q = torch.arange(-8, 8, dtype=torch.int8).reshape(2, 8)
        p = pack_int4(q)
        self.assertEqual(p.shape, (2, 4))
        self.assertEqual(int(p[0, 0]), 0x98)
        self.assertTrue(torch.equal(unpack_int4(p), q))

    def test_invalid_codes_rejected(self):
        for q in [torch.tensor([[8, 0]]), torch.tensor([[.1, 0.]]), torch.zeros(2, 3, dtype=torch.int8)]:
            with self.assertRaises(ValueError):
                pack_int4(q)

    def test_zero_weight_has_positive_scales(self):
        q, s = group_quantize(torch.zeros(4, 128))
        self.assertTrue((s > 0).all())
        self.assertTrue(torch.equal(dequantize(q, s), torch.zeros(4, 128).half()))

    def test_collector_samples_across_utterances(self):
        layer = nn.Linear(128, 4)
        c = ActivationCollector(layer, utterances=4, sample_tokens=8)
        for i in range(4):
            layer(torch.full((1, 3, 128), float(i)))
        stat = c.finish()
        self.assertEqual(stat['tokens'], 12)
        torch.testing.assert_close(stat['mean_abs'], torch.full((128,), 1.5))
        self.assertEqual(stat['samples'][:, 0].tolist(), [0., 0., 1., 1., 2., 2., 3., 3.])

    def test_checkpoint_installs_only_eligible_layer(self):
        from calibrate_local_awq import install_checkpoint
        from model_adapter import sha256
        from precision import DEFAULT_POLICY
        wrapper = nn.Module()
        wrapper.model = nn.Module()
        wrapper.model.encoder = nn.Sequential(nn.Linear(128, 64).half())
        wrapper.precision_policy = {'quantized': False}
        layer = wrapper.model.encoder[0]
        q, scales = group_quantize(layer.weight)
        packed = PackedInt4Linear(pack_int4(q), scales, torch.ones(128).half(), layer.bias)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'model.pt').write_bytes(b'test-model-identity')
            checkpoint = {'schema_version': 1, 'kind': 'local_awq_packed_reference',
                          'model_sha256': sha256(root / 'model.pt'), 'policy_sha256': sha256(DEFAULT_POLICY),
                          'layers': {'model.encoder.0': packed.artifact()}, 'floating_state': {}}
            torch.save(checkpoint, root / 'packed.pt')
            install_checkpoint(wrapper, root / 'packed.pt', root, 'cpu')
            self.assertIsInstance(wrapper.model.encoder[0], PackedInt4Linear)
            self.assertEqual(wrapper.precision_policy['integer_layers'], 1)

    @unittest.skipUnless(torch.cuda.is_available(), 'FP16 GEMM test requires CUDA')
    def test_search_improves_or_matches_rtn_and_packed_execution(self):
        torch.manual_seed(42)
        layer = nn.Linear(128, 32, device='cuda', dtype=torch.float16)
        x = torch.randn(32, 128, device='cuda').half()
        stat = {'samples': x, 'mean_abs': x.float().abs().mean(0)}
        with torch.no_grad():
            best = search_awq(layer, stat, alpha_steps=2)
            self.assertLessEqual(best['mse'], best['rtn_mse'])
            packed = PackedInt4Linear(pack_int4(best['q']), best['scales'], best['pre_scale'], layer.bias)
            expected = torch.nn.functional.linear(x * best['pre_scale'], dequantize(best['q'], best['scales']), layer.bias)
            torch.testing.assert_close(packed(x), expected, rtol=0, atol=0)
            self.assertNotIn('_reference_weight', packed.state_dict())
            restored = PackedInt4Linear.from_artifact(packed.artifact(), 'cuda')
            torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)
            self.assertEqual(packed.packed_weight.numel() * 2, layer.weight.numel())


if __name__ == '__main__':
    unittest.main()
