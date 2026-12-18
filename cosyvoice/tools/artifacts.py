#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Content-addressed provenance for this component's fresh build/model chain."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PIN = 'f9cc74623d95d7acf1addab6026b9d410ba81f52'
BINARIES = ('bin/duplex', 'bin/acoustic', 'bin/tokenize', 'bin/llm_build',
            'lib/libcosyEdgeAppend.so', 'lib/libNvInfer_edgellm_plugin.so',
            'edgellm-sdk/cpp/libedgellmKernels.a')
ENGINES = ('edge_engine', 'flow_encoder', 'flow_estimator', 'hift_engine')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    files = [ROOT / n for n in ('CMakeLists.txt', 'exports.map', 'server.py', 'runtime_config.py', 'config/runtime.json')]
    for directory in ('src', 'include', 'tools'):
        files.extend(p for p in (ROOT / directory).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'
                     and not p.name.endswith('.local.sh'))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def build_manifest():
    path = ROOT / 'build/manifest.json'
    data = json.loads(path.read_text())
    if data['sdk_commit'] != PIN:
        raise RuntimeError('Wrong SDK pin; rebuild tools/build.sh')
    # Source/config hashes are provenance, not a runtime compatibility gate.
    # CMake handles source dependencies when the build command is requested.
    for name, sha in data['artifacts'].items():
        if digest(ROOT / 'build' / name) != sha:
            raise RuntimeError(f'Build artifact changed: {name}; rebuild, no legacy fallback')
    return data


def verify_model(model, files):
    build = build_manifest()
    manifest = json.loads((Path(model) / 'fresh-artifacts.json').read_text())
    # A different runtime build_id alone does not invalidate TensorRT plans.
    # Check plan integrity and the plugin used to build them independently.
    expected_plugin = manifest.get('plugin_sha256')
    if expected_plugin is None:
        # Read-only compatibility with provenance from before the layout change.
        candidates = [ROOT / 'build/manifest.json', ROOT / 'logs/engine-build-runtime.json']
        for candidate in candidates:
            if candidate.is_file():
                recorded = json.loads(candidate.read_text())
                if recorded.get('build_id') == manifest.get('build_id'):
                    expected_plugin = recorded['artifacts']['lib/libNvInfer_edgellm_plugin.so']
                    break
        if expected_plugin is None:
            raise RuntimeError('Missing engine plugin provenance; cannot verify plugin compatibility')
    for name in ENGINES:
        p = Path(files[name])
        if p.is_symlink() or digest(p) != manifest['engines'][name]:
            raise RuntimeError(f'Engine missing, substituted or changed: {p}')
    for key, sha in manifest['resources'].items():
        if digest(files[key]) != sha:
            raise RuntimeError(f'Model resource changed: {key}')
    if digest(files['plugin']) != expected_plugin:
        raise RuntimeError('Plugin differs from the one recorded for these engines; validate/rebuild the affected engine')
    return manifest


def validate_sdk_state(commit, status, submodules):
    """googletest is excluded only because this fixed pipeline sets BUILD_UNIT_TESTS=OFF."""
    if commit != PIN:
        raise RuntimeError('SDK commit does not match fixed pin')
    if any(line != ' M 3rdParty/googletest' for line in status.splitlines()):
        raise RuntimeError('SDK has disallowed source/submodule changes')
    required = {'3rdParty/NVTX': 'f71a0342a464b8580ac8573e4349086a631c3992',
                '3rdParty/nlohmannJson': '22db828de4e24818599931dca17e0f111e1e895f'}
    seen = set()
    excluded = None
    for line in submodules.splitlines():
        fields = line[1:].split()
        if len(fields) < 2:
            raise RuntimeError('Malformed SDK submodule status')
        sha, path = fields[:2]
        if path == '3rdParty/googletest':
            if line[0] not in ' +' or len(sha) != 40:
                raise RuntimeError('Excluded googletest must still have a readable initialized HEAD')
            excluded = {'path': path, 'actual_commit': sha, 'status_prefix': line[0],
                        'used': False, 'reason': 'BUILD_UNIT_TESTS=OFF'}
        elif path in required and line[0] == ' ' and sha == required[path]:
            seen.add(path)
        else:
            raise RuntimeError(f'SDK used/unknown submodule mismatch: {line}')
    if seen != set(required) or excluded is None:
        raise RuntimeError('Missing SDK submodule evidence')
    return {'sdk_commit': commit, 'sdk_dirty': bool(status), 'sdk_status': status,
            'sdk_submodules': submodules, 'excluded_submodules': [excluded],
            'build_unit_tests': False}


def sdk_state():
    sdk = Path(os.environ['LLM_SDK_DIR'])
    def git(*args):
        return subprocess.check_output(['git', '-C', str(sdk), *args], text=True)
    return validate_sdk_state(git('rev-parse', 'HEAD').strip(), git('status', '--porcelain'),
                              git('submodule', 'status', '--recursive'))


def record_build(arch):
    data = {**sdk_state(),
            'arch': arch, 'sources': source_hashes(),
            'artifacts': {n: digest(ROOT / 'build' / n) for n in BINARIES},
            'cuda': subprocess.check_output([os.environ['CUDA_HOME'] + '/bin/nvcc', '--version'], text=True),
            'builder_utils_generated': digest(ROOT / 'build/cmake/generated/builderUtils.cpp'),
            'trt_headers': os.environ['TRT_PACKAGE_DIR'], 'trt_libraries': os.environ['TRT_LIB_DIR'],
            'builder_threads': 4, 'workspace_bytes': 2 << 30}
    data['build_id'] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    (ROOT / 'build/manifest.json').write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('op', choices=('record-build', 'check-build', 'check-sdk'))
    parser.add_argument('--arch', choices=('87', '89'))
    args = parser.parse_args()
    if args.op == 'record-build':
        if not args.arch:
            parser.error('--arch required')
        record_build(args.arch)
    elif args.op == 'check-sdk':
        print(json.dumps(sdk_state(), indent=2))
    else:
        print(json.dumps(build_manifest(), indent=2))
