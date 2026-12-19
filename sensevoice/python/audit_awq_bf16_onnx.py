"""Byte-audit BF16 AWQ ONNX against its packed checkpoint before engine build.

Every quantized GEMM must consume the exact checkpoint packed bytes, BF16
scales and BF16 activation pre-scale. This is not runtime validation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('kind') != 'ffn_awq_bf16_reference_v1':
        raise ValueError('Expected AWQ BF16 checkpoint')
    graph = onnx.load(str(args.onnx))
    onnx.checker.check_model(graph)
    tensors = {t.name: t for t in graph.graph.initializer}
    producers = {output: node for node in graph.graph.node for output in node.output}
    def resolve(name, visited=None):
        visited = set() if visited is None else visited
        if name in visited:
            raise ValueError('Cycle in constant aliases')
        visited.add(name)
        if name in tensors:
            return tensors[name]
        node = producers.get(name)
        if node is not None and node.op_type == 'Identity':
            return resolve(node.input[0], visited)
        raise ValueError(f'Missing constant {name}')
    def check(tensor, expected):
        expected = expected.detach().cpu().contiguous()
        if list(tensor.dims) != list(expected.shape):
            raise ValueError(f'Shape mismatch: {tensor.name}')
        dtype = onnx.TensorProto.BFLOAT16 if expected.dtype == torch.bfloat16 else onnx.TensorProto.INT8
        if tensor.data_type != dtype:
            raise ValueError(f'Dtype mismatch: {tensor.name}')
        if expected.dtype == torch.bfloat16:
            bits = np.frombuffer(tensor.raw_data, dtype=np.int16).copy()
            actual = torch.from_numpy(bits).view(torch.bfloat16).reshape(expected.shape)
        else:
            actual = torch.from_numpy(numpy_helper.to_array(tensor).copy())
        # Compare raw BF16 bits as well as integer bytes, without float coercion.
        left = actual.view(torch.int16) if actual.dtype == torch.bfloat16 else actual
        right = expected.view(torch.int16) if expected.dtype == torch.bfloat16 else expected
        if not torch.equal(left, right):
            raise ValueError(f'Weight/scale bytes differ: {tensor.name}')
    plugin_nodes = [n for n in graph.graph.node if n.domain == 'trt.plugins'
                    and n.op_type == 'SenseVoiceFfnW4BF16Gemm']
    if len(plugin_nodes) != 139 or len(checkpoint['layers']) != 139:
        raise ValueError('Unexpected FFN allowlist size')
    seen = set()
    for node in plugin_nodes:
        packed_input = node.input[1]
        if not packed_input.endswith('.packed_weight'):
            raise ValueError('Unexpected packed weight name')
        module_name = packed_input[:-len('.packed_weight')]
        if module_name in seen or module_name not in checkpoint['layers']:
            raise ValueError('Duplicate/unknown quantized module')
        seen.add(module_name)
        artifact = checkpoint['layers'][module_name]
        check(resolve(packed_input), artifact['packed_weight'])
        check(resolve(node.input[2]), artifact['scales'])
        prescale = producers.get(node.input[0])
        if prescale is None or prescale.op_type != 'Mul':
            raise ValueError('Missing explicit AWQ activation Mul')
        inputs = [name for name in prescale.input if name.endswith('.pre_scale')]
        if inputs != [module_name + '.pre_scale']:
            raise ValueError('AWQ scale belongs to the wrong Linear')
        check(resolve(inputs[0]), artifact['pre_scale'])
    if seen != set(checkpoint['layers']):
        raise ValueError('Missing checkpoint layer')
    # Only constants used by the graph are allowed for quantized-module scope;
    # a full-size BF16 reference cache must never become persistent ONNX data.
    for name in tensors:
        if '_reference_weight' in name:
            raise ValueError('Dense reference cache was exported')
    result = {'status': 'AWQ_packed_weights_scales_prescales_bitwise_match',
              'onnx_sha256': digest(args.onnx), 'checkpoint_sha256': digest(args.checkpoint),
              'quantized_layers_checked': len(seen),
              'flow_ABI': checkpoint['contract']['packing'],
              'full_TensorRT_execution_verified': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
