"""Make attention graph-visible floating tensors uniformly BF16.

Starts from the AWQ BF16 checkpoint export (NOT the widened FP32 engine).
Only attention-local FP32 casts/constants become BF16; FFN packed bytes,
scales/pre-scales, FP32 protected Linears and outside normalization stay intact.
BF16 MatMul/Softmax graph I/O types do not mandate BF16 internal accumulation.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import onnx
import torch

from promote_attention_fp32 import SCOPE
from ffn_bf16_quant import bf16_proto


def transform(source):
    graph = copy.deepcopy(source)
    changed_casts = changed_constants = 0
    scopes = {SCOPE.match(n.name).group(0) for n in source.graph.node if SCOPE.match(n.name)}
    if len(scopes) != 70:
        raise ValueError(f'Expected 70 attention scopes; got {len(scopes)}')
    producers = {o:n for n in source.graph.node for o in n.output}
    constants = {t.name:t for t in source.graph.initializer}
    # The expected source has BF16 attention weight initializers. Do not silently
    # narrow an arbitrary FP32 graph or modify shared non-attention weights.
    for node in source.graph.node:
        if not SCOPE.match(node.name):
            continue
        for name in node.input:
            if name in constants and constants[name].data_type == onnx.TensorProto.FLOAT:
                raise ValueError(f'Unexpected external FP32 attention initializer {name}')
    for node in graph.graph.node:
        if not SCOPE.match(node.name):
            continue
        for attr in node.attribute:
            if node.op_type == 'Cast' and attr.name == 'to' and attr.i == onnx.TensorProto.FLOAT:
                attr.i = onnx.TensorProto.BFLOAT16
                changed_casts += 1
            if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == onnx.TensorProto.FLOAT:
                values = onnx.numpy_helper.to_array(attr.t).copy()
                t = torch.from_numpy(values).bfloat16()
                attr.t.CopyFrom(bf16_proto(attr.t.name, t))
                changed_constants += 1
    for info in graph.graph.value_info:
        producer = producers.get(info.name)
        if producer and SCOPE.match(producer.name) and info.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            info.type.tensor_type.elem_type = onnx.TensorProto.BFLOAT16
    # Nothing persisted as an initializer may change: includes all AWQ state.
    if [t.SerializeToString() for t in graph.graph.initializer] != [t.SerializeToString() for t in source.graph.initializer]:
        raise AssertionError('Initializer bytes changed')
    for before,after in zip(source.graph.node,graph.graph.node):
        if not SCOPE.match(before.name) and before.SerializeToString() != after.SerializeToString():
            raise AssertionError('Non-attention node changed')
    onnx.checker.check_model(graph)
    return graph, {'attention_modules':len(scopes),'changed_FP32_casts':changed_casts,
                   'changed_FP32_constants':changed_constants,
                   'all_initializers_and_nonattention_nodes_byte_identical':True,
                   'attention_graph_visible_floating_dtype':'BF16',
                   'internal_accumulation':'implementation_dependent_not_forced_BF16',
                   'status':'exported_NOT_engine_or_accuracy_validated'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a new graph path')
    model,report=transform(onnx.load(str(args.source)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,str(args.output))
    report.update(source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                  output_bytes=args.output.stat().st_size)
    args.output.with_suffix('.precision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
