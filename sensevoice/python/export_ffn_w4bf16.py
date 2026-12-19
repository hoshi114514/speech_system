"""Rewrite only SenseVoice BF16 FFN MatMuls to the adapted Flow Edge64 plugin.

Uses source BF16 weights, RTN symmetric group128 scales rounded to BF16. All
non-FFN graph nodes/retained initializer bytes are audited unchanged. Not AWQ.
"""
import argparse
import collections
import json
from pathlib import Path

import onnx
from onnx import helper, numpy_helper

from ffn_bf16_quant import bf16_from_proto, bf16_proto, quantize
from model_adapter import sha256

PLUGIN = 'SenseVoiceFfnW4BF16Gemm'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.output.with_suffix('.quantization.json').exists():
        raise FileExistsError('Refusing to overwrite quantized output')
    model = onnx.load(str(args.input))
    original = {t.name: t for t in model.graph.initializer}
    chosen = [n for n in model.graph.node if n.op_type == 'MatMul'
              and any(s in n.name for s in ('/feed_forward/w_1/MatMul', '/feed_forward/w_2/MatMul'))]
    shapes = collections.Counter(tuple(original[n.input[1]].dims) for n in chosen)
    if shapes != {(512, 2048): 70, (2048, 512): 70}:
        raise ValueError(f'Unexpected FFN layers or shapes: {shapes}')
    selected_names = {n.name for n in chosen}
    untouched = {n.name: n.SerializeToString() for n in model.graph.node if n.name not in selected_names}
    added, replaced, details = [], set(), []
    for node in chosen:
        weight_name = node.input[1]
        weight = bf16_from_proto(original[weight_name])
        k, n = weight.shape
        packed, scales, recon, _ = quantize(weight)
        qname, sname = weight_name + '_packed_int4', weight_name + '_bf16_group128'
        added.extend([numpy_helper.from_array(packed.numpy(), qname), bf16_proto(sname, scales)])
        output, activation, name = list(node.output), node.input[0], node.name
        node.CopyFrom(helper.make_node(PLUGIN, [activation, qname, sname], output, name=name,
                                      domain='trt.plugins', gemm_k=k, gemm_n=n, group_size=128,
                                      plugin_version='1', plugin_namespace=''))
        replaced.add(weight_name)
        delta = recon.float() - weight.float()
        details.append({'name': name, 'shape': [k, n], 'original_bytes': weight.numel() * 2,
                        'packed_bytes': packed.numel(), 'scale_bytes': scales.numel() * 2,
                        'weight_relative_rmse': float(delta.square().mean().sqrt() / weight.float().square().mean().sqrt())})
    remaining_uses = {x for node in model.graph.node for x in node.input}
    if remaining_uses & replaced:
        raise ValueError('Selected FFN weights are shared with an untouched node')
    retained = [t for t in model.graph.initializer if t.name not in replaced]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained + added)
    model.opset_import.extend([helper.make_opsetid('trt.plugins', 1)])
    for node in model.graph.node:
        if node.name not in selected_names and node.SerializeToString() != untouched[node.name]:
            raise AssertionError('Non-FFN node changed')
    if any(t.SerializeToString() != original[t.name].SerializeToString() for t in retained):
        raise AssertionError('Non-FFN initializer changed')
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    report = {'status': 'FFN_INT4_BF16_ONNX_exported_NOT_full_engine_validated',
              'source_sha256': sha256(args.input), 'onnx_sha256': sha256(args.output),
              'algorithm': 'RTN_group128_from_BF16_NOT_AWQ', 'plugin': PLUGIN,
              'packing': 'Q[K,N/2] INT8 byte container, even N low nibble; S[K/128,N] BF16',
              'layers': len(chosen), 'quantized_weights': sum(k*n*c for (k,n),c in shapes.items()),
              'original_ffn_weight_bytes': sum(r['original_bytes'] for r in details),
              'packed_ffn_and_scale_bytes': sum(r['packed_bytes'] + r['scale_bytes'] for r in details),
              'all_non_FFN_nodes_and_retained_initializer_bytes_unchanged': True,
              'onnx_bytes': args.output.stat().st_size, 'details': details}
    args.output.with_suffix('.quantization.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'details'}, indent=2))


if __name__ == '__main__':
    main()
