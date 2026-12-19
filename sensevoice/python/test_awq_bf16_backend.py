"""Check real AWQ checkpoint tensors against the Flow-derived BF16 CUDA kernel.

Includes AWQ pre-scale and separate BF16 bias addition. This is an actual CUDA
kernel gate on stored quantized weights, not a full-model TensorRT CER test.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import torch
from ffn_bf16_quant import FORMAT, dequantize


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def test_serialized_layer(artifact, name, library, output_dir):
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T
    import tensorrt as trt
    from ffn_bf16_quant import bf16_proto
    packed, scales, pre, bias = [artifact[key].cuda() if artifact[key] is not None else None
                                for key in ('packed_weight', 'scales', 'pre_scale', 'bias')]
    k, half_n = packed.shape
    n = half_n * 2
    initializers = [nh.from_array(packed.cpu().numpy(), 'q'), bf16_proto('s', scales), bf16_proto('pre', pre)]
    nodes = [h.make_node('Mul', ['x', 'pre'], ['scaled']),
             h.make_node('SenseVoiceFfnW4BF16Gemm', ['scaled', 'q', 's'], ['gemm'],
                         domain='trt.plugins', gemm_k=k, gemm_n=n, group_size=128,
                         plugin_version='1', plugin_namespace='')]
    if bias is not None:
        initializers.append(bf16_proto('bias', bias))
        nodes.append(h.make_node('Add', ['gemm', 'bias'], ['y']))
    else:
        nodes.append(h.make_node('Identity', ['gemm'], ['y']))
    graph = h.make_graph(nodes, 'actual_awq_layer',
                         [h.make_tensor_value_info('x', T.BFLOAT16, [1, 'M', k])],
                         [h.make_tensor_value_info('y', T.BFLOAT16, [1, 'M', n])], initializers)
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 17), h.make_opsetid('trt.plugins', 1)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(model.SerializeToString()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 0
    config.max_aux_streams = 0
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 128 * 1024 ** 2)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    profile = builder.create_optimization_profile()
    profile.set_shape('x', (1, 1, k), (1, 128, k), (1, 480, k))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(net, config)
    if plan is None:
        raise RuntimeError('Actual AWQ single-layer engine build failed')
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f'{k}_{n}.engine').write_bytes(bytes(plan))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError('Cannot deserialize actual AWQ single-layer engine')
    context = engine.create_execution_context()
    weight_kn = dequantize(packed, scales)
    stream = torch.cuda.Stream()
    result = []
    for m in (1, 31, 128, 480):
        x = torch.randn(1, m, k, device='cuda', dtype=torch.bfloat16)
        y = torch.empty(1, m, n, device='cuda', dtype=torch.bfloat16)
        if not context.set_input_shape('x', tuple(x.shape)):
            raise RuntimeError('Cannot set actual AWQ shape')
        if not context.set_tensor_address('x', x.data_ptr()) or not context.set_tensor_address('y', y.data_ptr()):
            raise RuntimeError('Cannot bind actual AWQ tensors')
        stream.wait_stream(torch.cuda.current_stream())
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError('Actual AWQ enqueue failed')
        stream.synchronize()
        expected = ((x * pre).float() @ weight_kn.float()).bfloat16()
        if bias is not None:
            expected = expected + bias
        error = float((y.float() - expected.float()).square().mean().sqrt()
                      / expected.float().square().mean().sqrt().clamp_min(1e-30))
        row = {'module': name, 'frames': m, 'relative_rmse': error,
               'passed': bool(torch.isfinite(y).all()) and error < .002}
        result.append(row)
        print(json.dumps({'serialized_engine': row}), flush=True)
        if not row['passed']:
            raise AssertionError('Actual AWQ TRT single layer parity failed')
    inspector = engine.create_engine_inspector()
    (output_dir / f'{k}_{n}.inspector.json').write_text(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--plugin', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--test-serialized-engine', action='store_true',
                   help='Also build and execute single-layer ONNX/TensorRT with actual AWQ pre-scale')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new report path')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('kind') != 'ffn_awq_bf16_reference_v1':
        raise ValueError('Expected BF16 AWQ checkpoint')
    if checkpoint['contract']['output_rounding'] != 'BF16_GEMM_output_then_separate_BF16_bias_Add':
        raise ValueError('Checkpoint does not match bias rounding contract')
    torch.manual_seed(20261219)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    library = ctypes.CDLL(str(args.plugin.resolve()), mode=ctypes.RTLD_GLOBAL)
    launch = library.ffn_w4bf16_launch
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    chosen = []
    for suffix in ('.feed_forward.w_1', '.feed_forward.w_2'):
        choices = [(name, a) for name, a in checkpoint['layers'].items() if name.endswith(suffix)]
        # Prefer non-identity pre-scale so the test cannot accidentally omit AWQ.
        chosen.append(max(choices, key=lambda pair: float((pair[1]['pre_scale'].float() - 1).abs().max())))
    results = []
    stream = torch.cuda.Stream()
    for name, artifact in chosen:
        if artifact['format'] != FORMAT:
            raise ValueError('Wrong packed ABI')
        packed, scales, pre, bias = [artifact[key].cuda() if artifact[key] is not None else None
                                    for key in ('packed_weight', 'scales', 'pre_scale', 'bias')]
        weight_kn = dequantize(packed, scales)
        k, n = weight_kn.shape
        for m in (1, 31, 128, 480):
            for amplitude in (1., 2. ** 20):
                x = (torch.randn(1, m, k, device='cuda') * amplitude).bfloat16()
                scaled = x * pre
                output = torch.empty(1, m, n, device='cuda', dtype=torch.bfloat16)
                stream.wait_stream(torch.cuda.current_stream())
                status = launch(scaled.data_ptr(), packed.data_ptr(), scales.data_ptr(), output.data_ptr(),
                                m, n, k, stream.cuda_stream)
                if status:
                    raise RuntimeError(f'Kernel launch failed: {status}')
                stream.synchronize()
                actual = output if bias is None else output + bias
                reference = (scaled.float() @ weight_kn.float()).bfloat16()
                if bias is not None:
                    reference = reference + bias
                relative = float((actual.float() - reference.float()).square().mean().sqrt()
                                 / reference.float().square().mean().sqrt().clamp_min(1e-30))
                passed = bool(torch.isfinite(actual).all()) and relative < .002
                row = {'name': name, 'k': k, 'n': n, 'frames': m, 'input_amplitude': amplitude,
                       'pre_scale_max_deviation_from_one': float((pre.float() - 1).abs().max()),
                       'relative_rmse_vs_BF16_rounded_FP32_reference': relative,
                       'max_abs_output': float(actual.float().abs().max()), 'passed': passed}
                results.append(row)
                print(json.dumps(row), flush=True)
                if not passed:
                    raise AssertionError('Real AWQ checkpoint kernel parity failed')
    serialized_results = []
    if args.test_serialized_engine:
        for name, artifact in chosen:
            serialized_results.extend(test_serialized_layer(artifact, name, library, args.output.with_suffix('')))
    report = {'status': 'real_AWQ_weights_prescale_bias_kernel_parity_passed',
              'serialized_single_layer_results': serialized_results,
              'checkpoint_sha256': digest(args.checkpoint), 'plugin_sha256': digest(args.plugin),
              'gpu': torch.cuda.get_device_name(), 'cases': results,
              'full_model_TensorRT_CER_verified': False, 'Jetson_verified': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
