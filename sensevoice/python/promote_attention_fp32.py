"""Promote entire SAN-M attention islands to FP32, keep AWQ FFNs byte-identical.

The source BF16 attention weight values are widened exactly to FP32; this is
not a reload of original unrounded PT weights. BF16->FP32 input and FP32->BF16
output casts explicitly isolate each island from the unchanged FFN/residual
contract. Parser-derived source tensor metadata is required for safe cuts.
"""
import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


SCOPE = re.compile(r'^/(?:encoders0\.\d+|encoders\.\d+|tp_encoders\.\d+)/self_attn/')


def widen_tensor(tensor, name=None):
    if tensor.data_type != onnx.TensorProto.BFLOAT16:
        raise ValueError('Expected source BF16 constant')
    if not tensor.raw_data:
        raise ValueError('BF16 raw_data required')
    array = (np.frombuffer(tensor.raw_data, dtype='<u2').astype('<u4') << 16).view('<f4').reshape(tensor.dims)
    return numpy_helper.from_array(array.copy(), name or tensor.name)


def transform(source, metadata):
    graph = copy.deepcopy(source)
    original_constants = {t.name:t for t in source.graph.initializer}
    producers = {o:n for n in source.graph.node for o in n.output}
    consumers = {}
    for n in source.graph.node:
        for name in n.input:
            consumers.setdefault(name, []).append(n)
    graph_outputs = {x.name for x in source.graph.output}
    scopes = sorted({SCOPE.match(n.name).group(0) for n in source.graph.node if SCOPE.match(n.name)})
    if len(scopes) != 70:
        raise ValueError(f'Expected 70 attention islands, got {len(scopes)}')
    def constant(name, visited=None):
        visited = set() if visited is None else visited
        if name in visited:
            raise ValueError('Constant alias cycle')
        visited.add(name)
        if name in original_constants:
            return original_constants[name]
        n = producers.get(name)
        if n is not None and n.op_type == 'Identity':
            return constant(n.input[0], visited)
        if n is not None and n.op_type == 'Constant':
            return next((a.t for a in n.attribute if a.name == 'value'
                         and a.type == onnx.AttributeProto.TENSOR), None)
        return None
    def dtype(name):
        c = constant(name)
        if c is not None:
            return c.data_type
        if name not in metadata:
            raise ValueError(f'Missing boundary dtype: {name}')
        return metadata[name]['dtype']
    node_indices = {n.name:i for i,n in enumerate(source.graph.node)}
    additions, rewritten_nodes, widened_names, reports = [], [], {}, []
    original_ffn_constants = {name:t.SerializeToString() for name,t in original_constants.items()
                              if '.feed_forward.' in name}
    for scope in scopes:
        inside = [n for n in source.graph.node if n.name.startswith(scope)]
        produced = {o for n in inside for o in n.output}
        external = {i for n in inside for i in n.input if i and i not in produced}
        boundary_outputs = {name for name in produced if name in graph_outputs or
                            any(not c.name.startswith(scope) for c in consumers.get(name, []))}
        float_inputs = {name for name in external if dtype(name) == onnx.TensorProto.BFLOAT16}
        float_outputs = {name for name in boundary_outputs if dtype(name) == onnx.TensorProto.BFLOAT16}
        if len(float_outputs) != 1:
            raise ValueError(f'Expected one BF16 attention output for {scope}: {float_outputs}')
        input_names, output_names = {}, {name:name + '_attention_fp32_internal' for name in float_outputs}
        casts_in = []
        for name in sorted(float_inputs):
            c = constant(name)
            if c is not None:
                if name not in widened_names:
                    widened_names[name] = name + '_attention_fp32_weight'
                    additions.append(widen_tensor(c, widened_names[name]))
                input_names[name] = widened_names[name]
            else:
                new = name + '_for_' + scope.strip('/').replace('/', '_') + '_fp32'
                input_names[name] = new
                casts_in.append(helper.make_node('Cast', [name], [new], name=new + '_Cast', to=onnx.TensorProto.FLOAT))
        promoted = []
        for n in inside:
            node = copy.deepcopy(n)
            for i,name in enumerate(node.input):
                node.input[i] = input_names.get(name, output_names.get(name, name))
            for i,name in enumerate(node.output):
                node.output[i] = output_names.get(name, name)
            for attr in node.attribute:
                if node.op_type == 'Cast' and attr.name == 'to' and attr.i == onnx.TensorProto.BFLOAT16:
                    attr.i = onnx.TensorProto.FLOAT
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == onnx.TensorProto.BFLOAT16:
                    attr.t.CopyFrom(widen_tensor(attr.t))
            promoted.append(node)
        casts_out = [helper.make_node('Cast', [internal], [external_name],
                                     name=scope+'OutputToBF16', to=onnx.TensorProto.BFLOAT16)
                     for external_name,internal in output_names.items()]
        reports.append({'scope':scope,'promoted_nodes':len(promoted),
                        'BF16_to_FP32_dynamic_inputs':len(casts_in),
                        'FP32_to_BF16_output_boundaries':len(casts_out)})
        # Keep islands in their original graph order, not lexicographic order.
        rewritten_nodes.append((node_indices[inside[0].name], casts_in + promoted + casts_out))
    index_map = {index:nodes for index,nodes in rewritten_nodes}
    del graph.graph.node[:]
    for index,node in enumerate(source.graph.node):
        if index in index_map:
            graph.graph.node.extend(index_map[index])
        elif not SCOPE.match(node.name):
            graph.graph.node.append(copy.deepcopy(node))
    graph.graph.initializer.extend(additions)
    used = {name for node in graph.graph.node for name in node.input}
    keep = [t for t in graph.graph.initializer if t.name in used]
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(keep)
    # Export hoists shared constants between module scopes. Grouping an island
    # can move a use before those constants; topologically sort without changing
    # operator semantics. A genuine dependency cycle must fail, not be hidden.
    available = {x.name for x in graph.graph.input} | {t.name for t in graph.graph.initializer}
    pending = list(graph.graph.node)
    ordered = []
    while pending:
        next_pending = []
        for node in pending:
            if all(not name or name in available for name in node.input):
                ordered.append(node)
                available.update(node.output)
            else:
                next_pending.append(node)
        if len(next_pending) == len(pending):
            missing = {i for n in pending for i in n.input if i and i not in available}
            raise ValueError(f'Unresolved transformed graph dependencies: {sorted(missing)[:10]}')
        pending = next_pending
    del graph.graph.node[:]
    graph.graph.node.extend(ordered)
    # Update source annotations of internal tensors, preserve BF16 output cuts.
    boundaries = {n.output[0] for n in graph.graph.node if n.name.endswith('/OutputToBF16')}
    for info in graph.graph.value_info:
        node = producers.get(info.name)
        if node is not None and SCOPE.match(node.name) and info.name not in boundaries:
            if info.type.tensor_type.elem_type == onnx.TensorProto.BFLOAT16:
                info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    after = {t.name:t for t in graph.graph.initializer}
    for name,data in original_ffn_constants.items():
        if name not in after or after[name].SerializeToString() != data:
            raise AssertionError(f'AWQ FFN constant changed: {name}')
    old_plugins = {n.name:n.SerializeToString() for n in source.graph.node if n.domain == 'trt.plugins'}
    new_plugins = {n.name:n.SerializeToString() for n in graph.graph.node if n.domain == 'trt.plugins'}
    if old_plugins != new_plugins or len(new_plugins) != 139:
        raise AssertionError('AWQ plugin nodes changed')
    onnx.checker.check_model(graph)
    return graph, {'attention_modules':len(scopes), 'weights':'source_BF16_values_exactly_widened_to_FP32',
                   'AWQ_FFN_initializers_and_nodes_byte_identical':True,
                   'quantized_FFN_nodes':len(new_plugins),'FP32_attention_boundary':'BF16 input -> FP32 island -> BF16 output',
                   'islands':reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a new output file')
    source=onnx.load(str(args.source))
    metadata=json.loads(args.metadata.read_text())['tensors']
    output,report=transform(source,metadata)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(output,str(args.output))
    import hashlib
    report.update(source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                  output_bytes=args.output.stat().st_size,
                  status='attention_FP32_rewrite_NOT_yet_engine_or_CER_validated')
    args.output.with_suffix('.precision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='islands'},indent=2))


if __name__=='__main__':main()
