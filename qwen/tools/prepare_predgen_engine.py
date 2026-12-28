#!/usr/bin/env python3
"""Stage an independent multi-selection ONNX and owned builder source.

This is build preparation, NOT a draft verification runtime. External tensor data
and tokenizer assets are hardlinked; config and graph protobuf are independent.
Run with python -I. Refuses existing destinations and unsupported graph layouts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import onnx


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def patch_graph(model):
    inputs = {v.name: v for v in model.graph.input}
    outputs = {v.name: v for v in model.graph.output}
    selection = inputs['last_token_ids'].type.tensor_type
    logits = outputs['logits'].type.tensor_type
    if selection.elem_type != onnx.TensorProto.INT64 or len(selection.shape.dim) != 2:
        raise ValueError('Expected rank-2 INT64 last_token_ids')
    if selection.shape.dim[1].dim_value != 1 or len(logits.shape.dim) != 3 or logits.shape.dim[1].dim_value != 1:
        raise ValueError('Expected original single-selection graph')
    users = [n for n in model.graph.node if 'last_token_ids' in n.input]
    if len(users) != 1 or users[0].op_type != 'Unsqueeze':
        raise ValueError('Unsupported last_token_ids users')
    unsqueeze = users[0]
    gathers = [n for n in model.graph.node if unsqueeze.output[0] in n.input]
    if len(gathers) != 1 or gathers[0].op_type != 'GatherND':
        raise ValueError('Expected one GatherND selection')
    gather = gathers[0]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in gather.attribute}
    if attrs != {'batch_dims': 1}:
        raise ValueError('Expected GatherND batch_dims=1')
    # Validate the complete selected-state -> lm_head -> float logits chain.
    matmuls = [n for n in model.graph.node if gather.output[0] in n.input]
    if len(matmuls) != 1 or matmuls[0].op_type != 'MatMul':
        raise ValueError('Expected direct selected hidden-state lm_head MatMul')
    casts = [n for n in model.graph.node if matmuls[0].output[0] in n.input]
    if len(casts) != 1 or casts[0].op_type != 'Cast' or list(casts[0].output) != ['logits']:
        raise ValueError('Expected direct lm_head float logits output')
    changed = []
    names = {'last_token_ids', unsqueeze.output[0], gather.output[0], matmuls[0].output[0], 'logits'}
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if value.name in names:
            shape = value.type.tensor_type.shape
            if len(shape.dim) < 2 or shape.dim[1].dim_value != 1:
                raise ValueError(f'Unexpected selected tensor shape: {value.name}')
            shape.dim[1].dim_param = 'predgen_selected'
            changed.append(value.name)
    # No tensor data is loaded or rewritten. In particular external_data offsets,
    # paths, lengths, and AWQ external input names remain identical.
    return changed


def patch_builder(source, max_positions):
    start = source.index('bool LLMBuilder::setupVanillaProfiles(')
    end = source.index('bool LLMBuilder::setupEagleProfiles(', start)
    block = source[start:end]
    old = '''createDims({mBuilderConfig.maxBatchSize, 1}), createDims({mBuilderConfig.maxBatchSize, 1}));'''
    if block.count(old) != 2:
        raise ValueError('Unsupported pristine SDK vanilla profile source')
    # Only the prefill profile permits N selected positions. The existing AR
    # decoding profile remains EXACTLY one token/one selection for CUDA Graph.
    block = block.replace(old, f'''createDims({{mBuilderConfig.maxBatchSize, 1}}), createDims({{mBuilderConfig.maxBatchSize, {max_positions}}}));''', 1)
    return source[:start] + block + source[end:]


def prepare(source, destination, sdk_source, builder_output, max_candidates):
    if type(max_candidates) is not int or not 1 <= max_candidates <= 100:
        raise ValueError('max_candidates must be in [1, 100]')
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or builder_output.exists():
        raise ValueError('Refusing existing graph directory or builder source')
    if not destination.parent.is_dir() or not builder_output.parent.is_dir():
        raise ValueError('Create destination parents first')
    config = json.loads((source / 'onnx_config.json').read_text())
    if 'builder_config' in config:
        raise ValueError('Need exporter onnx_config.json, not runtime config')
    if config.get('eagle_base') or config.get('eagle_draft') or config.get('trt_native_ops'):
        raise ValueError('Only vanilla plugin-attention graph is supported')
    model = onnx.load(source / 'model.onnx', load_external_data=False)
    changed = patch_graph(model)
    builder = patch_builder(sdk_source.read_text(), max_candidates + 1)
    destination.mkdir()
    for asset in source.iterdir():
        if (asset.is_file() and asset.name not in ('model.onnx', 'config.json', 'onnx_config.json', 'llm.engine')
                and asset.name != 'predgen_build_manifest.json' and '.backup.' not in asset.name):
            os.link(asset, destination / asset.name)
    shutil.copy2(source / 'onnx_config.json', destination / 'config.json')
    shutil.copy2(source / 'onnx_config.json', destination / 'onnx_config.json')
    onnx.save_model(model, destination / 'model.onnx')
    # Path-based validation resolves external data from staged graph directory.
    onnx.checker.check_model(str(destination / 'model.onnx'))
    builder_output.write_text(builder)
    manifest = {
        'status': 'verification graph and builder prepared',
        'source': str(source), 'source_onnx_sha256': sha256(source / 'model.onnx'),
        'staged_onnx_sha256': sha256(destination / 'model.onnx'),
        'sdk_builder_sha256': sha256(sdk_source),
        'max_candidates': max_candidates, 'max_selected_positions': max_candidates + 1,
        'changed_shape_annotations': changed,
        'selection': 'existing Unsqueeze -> GatherND(batch_dims=1) -> MatMul -> Cast',
        'profile': 'prefill only; decode profile unchanged; no Eagle/tree attention',
        'external_assets': 'hardlinks, never rewrite these assets',
        'cuda_graph': 'single-token AR decode profile preserved; verification graph not implemented',
    }
    (destination / 'predgen_build_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


def candidate_count(value):
    if not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= 100:
        raise argparse.ArgumentTypeError('expected a decimal candidate count in [1, 100]')
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--sdk-builder-source', type=Path, required=True)
    parser.add_argument('--builder-output', type=Path, required=True)
    parser.add_argument('--max-candidates', type=candidate_count, metavar='1..100',
                        default=os.environ.get('QWEN_MAX_DRAFT_TOKENS', '100'))
    args = parser.parse_args()
    prepare(args.source, args.destination, args.sdk_builder_source, args.builder_output, args.max_candidates)


if __name__ == '__main__':
    main()
