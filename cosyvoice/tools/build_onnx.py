#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Build BF16 Flow or FP32 cached HiFT engines from existing ONNX; never import Torch."""
import argparse
import json
from pathlib import Path
import time


def build(kind, onnx, output):
    import tensorrt as trt
    if not onnx.is_file():
        raise FileNotFoundError(onnx)
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    builder.max_threads = 4
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    bf = trt.bfloat16
    expected = {
        'encoder': {'xs': bf, 'xs_lens': trt.int32},
        'estimator': {n: bf for n in ('x', 'mask', 'mu', 'spks', 'cond', 't', 'delta_t')},
        'hift': {**{n: trt.float32 for n in ('mel', 'phase_random', 'noise_random', 'cache_source')},
                 'cache_samples': trt.int32},
    }[kind]
    actual = {network.get_input(i).name: network.get_input(i).dtype for i in range(network.num_inputs)}
    if actual != expected:
        raise ValueError(f'{kind} ONNX I/O mismatch: actual={actual}, expected={expected}')
    dtype = trt.float32 if kind == 'hift' else bf
    if any(network.get_output(i).dtype != dtype for i in range(network.num_outputs)):
        raise ValueError(f'{kind} ONNX must expose {dtype} outputs')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.max_aux_streams = 0
    if kind == 'hift':
        config.clear_flag(trt.BuilderFlag.TF32)
        config.builder_optimization_level = 2
    else:
        config.set_flag(trt.BuilderFlag.BF16)
    profile = builder.create_optimization_profile()
    if kind == 'encoder':
        shapes = {'xs': ((1, 32, 512), (1, 256, 512), (1, 512, 512))}
    elif kind == 'estimator':
        shapes = {n: ((1, 80, 64), (1, 80, 512), (1, 80, 1024)) for n in ('x', 'mu', 'cond')}
        shapes['mask'] = ((1, 1, 64), (1, 1, 512), (1, 1, 1024))
    else:
        shapes = {
            'mel': ((1, 80, 2), (1, 80, 58), (1, 80, 58)),
            'noise_random': ((1, 960, 9), (1, 27840, 9), (1, 27840, 9)),
            'cache_source': ((1, 1, 960), (1, 1, 27840), (1, 1, 27840)),
            'phase_random': ((1, 9),) * 3, 'cache_samples': ((1,),) * 3,
        }
    for name, value in shapes.items():
        # TensorRT Python set_shape may return None on success (10.3).
        # Read the stored profile instead of treating that return as False.
        profile.set_shape(name, *value)
        stored = tuple(tuple(dims) for dims in profile.get_shape(name))
        if stored != value:
            raise RuntimeError(f'Cannot set {name} optimization profile: requested={value}, stored={stored}')
    config.add_optimization_profile(profile)
    print(json.dumps({'stage': kind, 'onnx': str(onnx), 'output': str(output),
                      'trt': trt.__version__, 'threads': 4, 'workspace': 2 << 30,
                      'profiles': shapes, 'fp32_tf32_off': kind == 'hift'}), flush=True)
    start = time.monotonic()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f'{kind} engine build failed; no old engine fallback')
    # Keep the previous engine until its replacement has successfully serialized.
    temporary = output.with_name(output.name + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(bytes(serialized))
    temporary.replace(output)
    result = {'kind': kind, 'trt': trt.__version__, 'seconds': time.monotonic() - start,
              'bytes': output.stat().st_size, 'profiles': shapes, 'threads': 4,
              'workspace': 2 << 30, 'fp16': False, 'bf16': kind != 'hift',
              'tf32': False if kind == 'hift' else 'default'}
    output.with_suffix('.build.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('encoder', 'estimator', 'hift'))
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.kind, args.onnx.resolve(), args.output.resolve())
