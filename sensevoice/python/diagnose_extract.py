"""Extract dependency-complete ONNX blocks/prefixes; never alter source weights.

Tensor metadata is from a parser-only TRT pass. Block cuts expose actual graph
boundary tensors; they are compile diagnostics, not standalone ASR models.
"""
import argparse
import copy
import json
from pathlib import Path

import onnx
from onnx import helper


def block_scopes():
    return ['/encoders0.0/'] + [f'/encoders.{i}/' for i in range(49)] + [f'/tp_encoders.{i}/' for i in range(20)]


def extract(source, metadata, scopes=None, output_tensor=None, stop_at=()):
    stop_at = set(stop_at)
    nodes = list(source.graph.node)
    producers = {output: i for i, node in enumerate(nodes) for output in node.output}
    initializers = {t.name: t for t in source.graph.initializer}
    selected = set()
    constant_cache = {}
    def constant(name, visiting=None):
        if name in initializers: return True
        if name in constant_cache: return constant_cache[name]
        visiting = set() if visiting is None else visiting
        if name in visiting or name not in producers: return False
        visiting.add(name)
        node = nodes[producers[name]]
        answer = node.op_type == 'Constant' or (node.op_type == 'Identity' and all(constant(i, visiting) for i in node.input if i))
        constant_cache[name] = answer
        return answer
    if scopes:
        selected = {i for i,n in enumerate(nodes) if any(n.name.startswith(scope) for scope in scopes)}
        if not selected: raise ValueError('No nodes matched scopes')
        # Include source constants/Identity aliases even outside module scope.
        def include_constant(name):
            if name in initializers or not name or not constant(name): return
            index = producers[name]
            if index in selected: return
            selected.add(index)
            for i in nodes[index].input: include_constant(i)
        for index in list(selected):
            for name in nodes[index].input: include_constant(name)
        output_tensor = output_tensor or nodes[max(selected)].output[0]
    else:
        if output_tensor not in producers: raise ValueError(f'Unknown output {output_tensor}')
        pending = [output_tensor]
        while pending:
            name = pending.pop()
            if name in stop_at or name in initializers or name not in producers: continue
            index = producers[name]
            if index in selected: continue
            selected.add(index)
            pending.extend(i for i in nodes[index].input if i)
    chosen = [copy.deepcopy(n) for i,n in enumerate(nodes) if i in selected]
    produced = {o for n in chosen for o in n.output}
    required = {i for n in chosen for i in n.input if i}
    external = sorted(required - produced - set(initializers))
    def value(name):
        if name not in metadata: raise ValueError(f'Missing tensor metadata {name}')
        item = metadata[name]
        # Preserve independent dynamic dimensions with stable symbolic names.
        shape = [d if d >= 0 else f'dyn_{j}' for j,d in enumerate(item['shape'])]
        return helper.make_tensor_value_info(name, item['dtype'], shape)
    graph = helper.make_graph(chosen, 'sensevoice_compile_diagnostic', [value(n) for n in external],
                              [value(output_tensor)],
                              [copy.deepcopy(t) for t in source.graph.initializer if t.name in required])
    model = helper.make_model(graph, opset_imports=list(source.opset_import), ir_version=source.ir_version)
    onnx.checker.check_model(model)
    return model, {'nodes': len(chosen), 'inputs': {n:metadata[n] for n in external},
                   'output': output_tensor, 'custom_nodes': sum(n.domain == 'trt.plugins' for n in chosen),
                   'initializer_bytes': sum(len(t.raw_data) for t in graph.initializer)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--blocks', default='0,1,49,50,69')
    p.add_argument('--prefixes', default='1,2,4,8,16')
    args = p.parse_args()
    if args.output_dir.exists(): raise FileExistsError('New extraction directory required')
    args.output_dir.mkdir(parents=True)
    source = onnx.load(str(args.source))
    metadata = json.loads(args.metadata.read_text())['tensors']
    scopes = block_scopes()
    cases = []
    for index in map(int, filter(None, args.blocks.split(','))):
        scope = scopes[index]
        output = scope + ('Add_output_0' if index == 0 else 'Add_1_output_0')
        model, report = extract(source, metadata, scopes=[scope], output_tensor=output)
        name = f'block_{index:02d}'
        onnx.save(model, str(args.output_dir / (name + '.onnx')))
        cases.append({'name': name, 'kind': 'block', 'index': index, **report})
    for count in map(int, filter(None, args.prefixes.split(','))):
        scope = scopes[count - 1]
        output = scope + ('Add_output_0' if count == 1 else 'Add_1_output_0')
        model, report = extract(source, metadata, output_tensor=output)
        name = f'prefix_{count:02d}'
        onnx.save(model, str(args.output_dir / (name + '.onnx')))
        cases.append({'name': name, 'kind': 'prefix', 'blocks': count, **report})
    (args.output_dir / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    for case in cases:
        print(case['name'], 'nodes', case['nodes'], 'inputs', list(case['inputs']), 'plugins', case['custom_nodes'])


if __name__ == '__main__': main()
