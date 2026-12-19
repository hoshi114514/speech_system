"""AWQ-BF16 activation-scale search, protected precision and Flow layout tests."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from awq_ffn_bf16 import AwqBf16Linear, ProtectedLinear, search
from ffn_bf16_quant import dequantize


class AwqBf16Tests(unittest.TestCase):
    def test_protected_linear_keeps_FP32_weight_and_BF16_boundary(self):
        layer = ProtectedLinear(torch.tensor([[73000.]]), None, output_bf16=True)
        output = layer(torch.ones(1, 1, dtype=torch.bfloat16))
        self.assertEqual(layer.weight.dtype, torch.float32)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreater(float(output), 65504.)

    def test_rejects_wrong_prescale_dtype(self):
        with self.assertRaises(ValueError):
            AwqBf16Linear(torch.zeros(128, 32, dtype=torch.int8),
                          torch.ones(1, 64, dtype=torch.bfloat16), torch.ones(128).half(), None)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA attention reference required')
    def test_attention_fp32_boundary_widens_weights_and_preserves_output_dtype(self):
        import model_adapter
        from model import MultiHeadedAttentionSANM
        from precision import SafeAttention
        from awq_ffn_bf16 import FP32AttentionBoundary
        original = SafeAttention(MultiHeadedAttentionSANM(2, 8, 8, 0., 3).cuda().bfloat16().eval(),
                                 residual_dtype=torch.bfloat16).eval()
        values = {n:p.detach().float().clone() for n,p in original.named_parameters()}
        boundary = FP32AttentionBoundary(original).eval()
        self.assertTrue(all(p.dtype == torch.float32 for p in boundary.parameters()))
        for name,value in values.items():
            torch.testing.assert_close(boundary.attention.get_parameter(name), value, atol=0, rtol=0)
        x = torch.randn(1, 7, 8, device='cuda', dtype=torch.bfloat16)
        mask = torch.ones(1, 1, 7, device='cuda', dtype=torch.bool)
        with torch.no_grad():
            y = boundary(x, mask)
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(y).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA BF16 attention required')
    def test_attention_uniform_bf16_intermediates(self):
        import model_adapter
        from model import MultiHeadedAttentionSANM
        from precision import SafeAttention
        from awq_ffn_bf16 import BF16AttentionBoundary
        source=SafeAttention(MultiHeadedAttentionSANM(2,8,8,0.,3).cuda().bfloat16().eval(),
                             residual_dtype=torch.bfloat16).eval()
        model=BF16AttentionBoundary(source).eval()
        x=torch.randn(1,7,8,device='cuda',dtype=torch.bfloat16)
        mask=torch.arange(7,device='cuda')[None,None,:]<5
        outputs=[]
        handles=[module.register_forward_hook(lambda m,a,y: outputs.append(y.dtype))
                 for module in (model.linear_q_k_v,model.fsmn_block,model.linear_out)]
        with torch.no_grad():
            y=model(x,mask)
        for handle in handles:handle.remove()
        self.assertEqual(y.dtype,torch.bfloat16)
        self.assertEqual(outputs,[torch.bfloat16]*3)
        self.assertTrue(torch.isfinite(y).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA FSMN reference required')
    def test_only_fsmn_convolution_promoted(self):
        from awq_ffn_bf16 import FP32FsmnBoundary
        conv=nn.Conv1d(8,8,3,groups=8,bias=False,device='cuda',dtype=torch.bfloat16)
        original=conv.weight.detach().float().clone()
        layer=FP32FsmnBoundary(conv)
        x=torch.randn(1,8,10,device='cuda',dtype=torch.bfloat16)
        with torch.no_grad():
            y=layer(x)
            ref=torch.nn.functional.conv1d(x.float(),original,groups=8).bfloat16()
        self.assertEqual(layer.conv.weight.dtype,torch.float32)
        self.assertEqual(y.dtype,torch.bfloat16)
        torch.testing.assert_close(y,ref,rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'BF16 GEMM requires CUDA')
    def test_awq_search_and_explicit_prescale_reference(self):
        torch.manual_seed(42)
        module = nn.Linear(128, 64, device='cuda', dtype=torch.bfloat16)
        x = torch.randn(64, 128, device='cuda').bfloat16()
        x[:, :8] *= 10
        stat = {'samples': x, 'mean_abs': x.float().abs().mean(0)}
        with torch.no_grad():
            result = search(module, stat, alpha_steps=4)
            self.assertLessEqual(result['mse'], result['rtn_mse'])
            layer = AwqBf16Linear(result['packed_weight'], result['scales'], result['pre_scale'], module.bias)
            expected = torch.nn.functional.linear(x * result['pre_scale'],
                dequantize(result['packed_weight'], result['scales']).T.contiguous(), None) + module.bias
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            self.assertNotIn('_reference_weight', layer.state_dict())
            artifact = layer.artifact()
            restored = AwqBf16Linear(*(artifact[k].cuda() for k in ('packed_weight','scales','pre_scale','bias')))
            torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)
            import onnx
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'awq_bf16.onnx'
                # Prewarm the nonpersistent reference cache; it must not become
                # a dense initializer in the custom plugin export.
                layer(x)
                torch.onnx.export(layer, (x.unsqueeze(0),), str(path), opset_version=17,
                                  custom_opsets={'trt.plugins': 1})
                graph = onnx.load(str(path))
                onnx.checker.check_model(graph)
            plugin = [n for n in graph.graph.node if n.op_type == 'SenseVoiceFfnW4BF16Gemm']
            self.assertEqual(len(plugin), 1)
            constants = {t.name:t for t in graph.graph.initializer}
            producers = {o:n for n in graph.graph.node for o in n.output}
            self.assertEqual(constants[plugin[0].input[1]].data_type, onnx.TensorProto.INT8)
            self.assertEqual(constants[plugin[0].input[2]].data_type, onnx.TensorProto.BFLOAT16)
            self.assertEqual(producers[plugin[0].input[0]].op_type, 'Mul')
            self.assertFalse(any(n.op_type in ('MatMul','Gemm') for n in graph.graph.node))
            self.assertFalse(any('_reference_weight' in t.name for t in graph.graph.initializer))


if __name__ == '__main__':
    unittest.main()
