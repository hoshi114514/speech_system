#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Build four fresh engines in <model>/engines; keep source/resources in place."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from artifacts import ROOT, ENGINES, digest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    model = ROOT.parent / 'models/cosyvoice'
    parser.add_argument('--model-root', '--resources', dest='model_root', type=Path, default=model,
                        help='Existing root containing aux, reference/ and tokenizer.json; never copied')
    parser.add_argument('--edge-onnx-dir', type=Path)
    parser.add_argument('--flow-onnx-dir', type=Path)
    parser.add_argument('--hift-onnx', type=Path)
    parser.add_argument('--output', type=Path,
                        help='Engine directory to rebuild/overwrite, exactly <model-root>/engines')
    args = parser.parse_args(argv)
    args.edge_onnx_dir = args.edge_onnx_dir or args.model_root / 'onnx/edge/llm'
    args.flow_onnx_dir = args.flow_onnx_dir or args.model_root / 'onnx/flow'
    args.hift_onnx = args.hift_onnx or args.model_root / 'onnx/hift/hift_cached.onnx'
    args.output = args.output or args.model_root / 'engines'
    return args


def publish_edge(staging, output, source):
    """SDK copies tokenizer/embedding too: publish only engine/config, check extras."""
    required = {'llm.engine', 'config.json'}
    generated = {p.name for p in staging.iterdir()}
    if not required <= generated:
        raise RuntimeError(f'Incomplete Edge build: {generated}')
    for path in staging.iterdir():
        if path.name in required:
            if not path.is_file() or path.is_symlink() or not path.stat().st_size:
                raise RuntimeError(f'Invalid Edge output: {path}')
        elif (not path.is_file() or path.is_symlink() or not (source / path.name).is_file()
              or digest(path) != digest(source / path.name)):
            raise RuntimeError(f'Unrecognized/changed SDK copy; retained for inspection: {path}')
    for name in sorted(required):
        destination = output / name
        (staging / name).replace(destination)
    # Only redundant SDK-generated copies; ONNX inputs stay untouched.
    for path in staging.iterdir():
        path.unlink()
    staging.rmdir()


def main():
    args = parse_args()
    model = args.model_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output != model / 'engines':
        raise ValueError('--output must be <model-root>/engines; resources stay at the model root')
    # Consume build.sh outputs, but do not validate or modify its source/runtime
    # manifest: model construction and native compilation are separate steps.
    builder = ROOT / 'build/bin/llm_build'
    plugin = ROOT / 'build/lib/libNvInfer_edgellm_plugin.so'
    for path in (builder, plugin):
        if not path.is_file():
            raise FileNotFoundError(f'Missing compiled tool: {path}; run tools/build.sh first')
    edge = args.edge_onnx_dir.expanduser().resolve()
    flow = args.flow_onnx_dir.expanduser().resolve()
    hift = args.hift_onnx.expanduser().resolve()
    config = json.loads((ROOT / 'config/runtime.json').read_text())
    files = {k: model / v for k, v in config['files'].items()}
    needed = [edge / 'model.onnx', edge / 'config.json', edge / 'tokenizer.json',
              flow / 'flow_encoder_bf16.onnx', flow / 'meanflow_estimator_bf16.onnx', hift]
    needed += [files[k] for k in ('aux_bin', 'aux_json', 'voice_bin', 'voice_json', 'tokenizer')]
    for path in needed:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    if digest(files['tokenizer']) != digest(edge / 'tokenizer.json'):
        raise RuntimeError('Root tokenizer differs from the Edge ONNX tokenizer')
    if hift != files['hift_onnx'].resolve():
        raise ValueError('HiFT source must match runtime onnx/hift/hift_cached.onnx; no link/copy is created')
    import onnx
    onnx.checker.check_model(str(edge / 'model.onnx'))
    output.mkdir(exist_ok=True)
    for directory in ('edge', 'flow', 'hift'):
        (output / directory).mkdir(exist_ok=True)
    # Once any engine may be replaced, the old all-complete record is stale.
    # Remove only this generated marker; ONNX/resources and runtime build stay intact.
    (model / 'fresh-artifacts.json').unlink(missing_ok=True)
    (ROOT / 'logs').mkdir(exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix='engines-', dir=ROOT / 'logs'))
    # Keep SDK's temporary source copies outside engines/. Retain failures for inspection.
    staging = logs / 'edge-staging'
    staging.mkdir()
    env = os.environ.copy()
    env['EDGELLM_PLUGIN_PATH'] = str(ROOT / 'build/lib/libNvInfer_edgellm_plugin.so')
    env['LD_LIBRARY_PATH'] = str(ROOT / 'build/lib') + ':' + env.get('LD_LIBRARY_PATH', '')
    jobs = [
        ('edge', [str(ROOT / 'build/bin/llm_build'), '--onnxDir', str(edge),
                  '--engineDir', str(staging), '--maxBatchSize', '1',
                  '--maxInputLen', '1024', '--maxKVCacheCapacity', '2048']),
        ('encoder', [sys.executable, str(ROOT / 'tools/build_onnx.py'), 'encoder', '--onnx',
                     str(flow / 'flow_encoder_bf16.onnx'), '--output', str(files['flow_encoder'])]),
        ('estimator', [sys.executable, str(ROOT / 'tools/build_onnx.py'), 'estimator', '--onnx',
                       str(flow / 'meanflow_estimator_bf16.onnx'), '--output', str(files['flow_estimator'])]),
        ('hift', [sys.executable, str(ROOT / 'tools/build_onnx.py'), 'hift', '--onnx', str(hift),
                  '--output', str(files['hift_engine'])]),
    ]
    evidence = {'builder_sha256': digest(builder),
                'plugin_sha256': digest(plugin),
                'inputs': {str(p): digest(p) for p in needed}, 'stages': [], 'logs': str(logs)}
    for path in edge.glob('*.data'):
        evidence['inputs'][str(path)] = digest(path)
    for name, command in jobs:
        logfile = logs / (name + '.log')
        print(json.dumps({'stage': name, 'command': command, 'log': str(logfile)}), flush=True)
        start = time.monotonic()
        with logfile.open('xb') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if name == 'edge':
            publish_edge(staging, output / 'edge', edge)
        else:
            engine = {'encoder': 'flow_encoder', 'estimator': 'flow_estimator', 'hift': 'hift_engine'}[name]
            files[engine].with_suffix('.build.json').rename(logs / (name + '.build.json'))
        evidence['stages'].append({'name': name, 'seconds': time.monotonic() - start})
        print(f'{name}: fresh engine built', flush=True)
    evidence['engines'] = {k: digest(files[k]) for k in ENGINES}
    evidence['resources'] = {k: digest(v) for k, v in files.items() if k not in ENGINES}
    evidence['paths'] = config['files']
    marker = model / 'fresh-artifacts.json'
    temporary = marker.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(evidence, indent=2) + '\n')
    temporary.replace(marker)
    print(f'ALL four engines complete: {model}/fresh-artifacts.json', flush=True)


if __name__ == '__main__':
    main()
