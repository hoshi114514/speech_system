"""Export AWQ-calibrated BF16 FFN weights using the Flow-derived plugin ABI.

Do not invoke the RTN ONNX rewriter: it would discard AWQ's pre-scale and
re-quantize the weights. The pre-scale is an explicit BF16 Mul before each GEMM.
"""
import argparse
import json
from pathlib import Path

import onnx
import torch

from awq_ffn_bf16 import CONTRACT, PROTECTED, load_source, install
from model_adapter import export_assets, inputs_for, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--audit-existing', action='store_true', help='Only audit an existing exported file; do not overwrite it')
    args = p.parse_args()
    if not args.audit_existing:
        if args.output.exists() or args.output.with_suffix('.quantization.json').exists():
            raise FileExistsError('Use a new output path')
        model, frontend, tokenizer = load_source(args.model, args.device)
        model = install(model, args.checkpoint, args.model, args.device)
        row = json.loads(args.manifest.read_text().splitlines()[0])
        inputs = inputs_for(row['wav'], frontend, args.device)
        with torch.inference_mode():
            logits, lengths = model(*inputs)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Refusing nonfinite export example')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.onnx.export(model, inputs, str(args.output), opset_version=17,
                              input_names=['speech', 'speech_lengths', 'language', 'textnorm'],
                              output_names=['ctc_logits', 'encoder_out_lens'],
                              dynamic_axes={'speech': {1: 'feature_frames'}, 'ctc_logits': {1: 'output_frames'}},
                              do_constant_folding=True, custom_opsets={'trt.plugins': 1})
    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    constants = {t.name: t for t in graph.graph.initializer}
    producers = {o:n for n in graph.graph.node for o in n.output}
    def constant_source(name):
        if name in constants:
            return constants[name]
        node = producers.get(name)
        if node is not None and node.op_type in ('Identity', 'Transpose'):
            return constant_source(node.input[0])
        return None
    plugins = [n for n in graph.graph.node if n.domain == 'trt.plugins' and n.op_type == 'SenseVoiceFfnW4BF16Gemm']
    if len(plugins) != 139:
        raise ValueError(f'Expected 139 AWQ FFN plugin nodes, got {len(plugins)}')
    for node in plugins:
        if 'feed_forward' not in node.name:
            raise ValueError('Non-FFN quantization detected')
        weight, scale = constants[node.input[1]], constants[node.input[2]]
        if weight.data_type != onnx.TensorProto.INT8 or scale.data_type != onnx.TensorProto.BFLOAT16:
            raise ValueError('Wrong plugin weight/scale dtype')
        producer = producers.get(node.input[0])
        if producer is None or producer.op_type != 'Mul':
            raise ValueError('Missing AWQ activation pre-scale')
        pre = [constant_source(i) for i in producer.input if i.endswith('.pre_scale')]
        if len(pre) != 1 or pre[0] is None or pre[0].data_type != onnx.TensorProto.BFLOAT16:
            raise ValueError('AWQ pre-scale missing/wrong precision')
    bad_casts = [n.name for n in graph.graph.node if n.op_type == 'Cast'
                 and any(a.name == 'to' and a.i in (14,15) for a in n.attribute)]
    if bad_casts:
        raise ValueError(f'Unexpected complex cast: {bad_casts}')
    for protected in PROTECTED:
        scope = ('/ctc_lo/' if protected == 'ctc.ctc_lo' else '/encoders.48/feed_forward/w_2/')
        dense = [n for n in graph.graph.node if scope in n.name and n.op_type == 'MatMul']
        if len(dense) != 1:
            raise ValueError(f'Protected FP32 Linear missing: {protected}; expected scope {scope}')
        weight = constant_source(dense[0].input[1])
        if weight is None or weight.data_type != onnx.TensorProto.FLOAT:
            raise ValueError(f'Protected FP32 weight missing: {protected}')
    report = {'status': 'AWQ_BF16_ONNX_exported_NOT_full_engine_validated',
              'contract': CONTRACT, 'checkpoint_sha256': sha256(args.checkpoint),
              'onnx_sha256': sha256(args.output), 'onnx_bytes': args.output.stat().st_size,
              'plugin_nodes': len(plugins), 'AWQ_pre_scale_Mul_verified': True,
              'protected_FP32_weights_verified': True,
              'native_TensorRT_CER_verified': False}
    args.output.with_suffix('.quantization.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
