"""Direct CUDA and TensorRT single-layer gates for adapted FFN W4BF16 Edge64."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import tensorrt as trt
import torch

from ffn_bf16_quant import quantize, bf16_proto


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plugin', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new report directory')
    args.output.mkdir(parents=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    lib = ctypes.CDLL(str(args.plugin.resolve()), mode=ctypes.RTLD_GLOBAL)
    fn = lib.ffn_w4bf16_launch
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    stream = torch.cuda.current_stream()
    results = []
    for k, n in ((512, 2048), (2048, 512)):
        w = (torch.randn(k, n, device='cuda') * .02).bfloat16()
        packed, scales, recon, _ = quantize(w)
        for m in (1, 31, 128, 480):
            for multiplier in (1., 2. ** 20):
                x = (torch.randn(1, m, k, device='cuda') * multiplier).bfloat16()
                y = torch.empty(1, m, n, device='cuda', dtype=torch.bfloat16)
                status = fn(x.data_ptr(), packed.data_ptr(), scales.data_ptr(), y.data_ptr(),
                            m, n, k, stream.cuda_stream)
                if status:
                    raise RuntimeError(f'Kernel launch failed: {status}')
                stream.synchronize()
                ref = (x.float() @ recon.float()).bfloat16()
                delta = y.float() - ref.float()
                relative = float(delta.square().mean().sqrt() / ref.float().square().mean().sqrt().clamp_min(1e-30))
                passed = bool(torch.isfinite(y).all()) and relative < .002
                item = {'k': k, 'n': n, 'm': m, 'input_multiplier': multiplier,
                        'max_abs_output': float(y.float().abs().max()),
                        'relative_rmse_vs_bf16_rounded_fp32_reference': relative, 'passed': passed}
                results.append(item)
                print(json.dumps(item), flush=True)
                if not passed:
                    raise AssertionError(item)
        # One serialized engine per shape: verify parser, plugin identity and I/O.
        graph = h.make_graph([h.make_node('SenseVoiceFfnW4BF16Gemm', ['x', 'q', 's'], ['y'],
                                        domain='trt.plugins', gemm_k=k, gemm_n=n, group_size=128,
                                        plugin_version='1', plugin_namespace='')],
                             'ffn_w4bf16_single', [h.make_tensor_value_info('x', T.BFLOAT16, [1, 'M', k])],
                             [h.make_tensor_value_info('y', T.BFLOAT16, [1, 'M', n])],
                             [nh.from_array(packed.cpu().numpy(), 'q'), bf16_proto('s', scales)])
        model = h.make_model(graph, opset_imports=[h.make_opsetid('', 17), h.make_opsetid('trt.plugins', 1)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        logger = trt.Logger(trt.Logger.WARNING)
        b = trt.Builder(logger)
        net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(net, logger)
        if not parser.parse(model.SerializeToString()):
            raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        config = b.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        config.max_aux_streams = 0
        config.builder_optimization_level = 0
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 128 * 1024 ** 2)
        profile = b.create_optimization_profile()
        profile.set_shape('x', (1, 1, k), (1, 128, k), (1, 480, k))
        config.add_optimization_profile(profile)
        plan = b.build_serialized_network(net, config)
        if plan is None:
            raise RuntimeError('Single-layer engine build failed')
        (args.output / f'{k}_{n}.engine').write_bytes(bytes(plan))
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        x = torch.randn(1, 31, k, device='cuda', dtype=torch.bfloat16)
        y = torch.empty(1, 31, n, device='cuda', dtype=torch.bfloat16)
        if not context.set_input_shape('x', tuple(x.shape)):
            raise RuntimeError('Cannot set single-layer shape')
        if not context.set_tensor_address('x', x.data_ptr()) or not context.set_tensor_address('y', y.data_ptr()):
            raise RuntimeError('Cannot bind single-layer I/O')
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError('Single-layer enqueue failed')
        stream.synchronize()
        ref = (x.float() @ recon.float()).bfloat16()
        rel = float((y.float() - ref.float()).square().mean().sqrt() / ref.float().square().mean().sqrt())
        if not torch.isfinite(y).all() or rel > .002:
            raise AssertionError(f'Engine parity failed: {rel}')
        inspector = engine.create_engine_inspector()
        (args.output / f'{k}_{n}.inspector.json').write_text(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        results.append({'k': k, 'n': n, 'single_layer_TRT_engine_passed': True,
                        'relative_rmse': rel, 'engine_bytes': len(bytes(plan))})
    report = {'status': 'direct_kernel_and_single_layer_engine_passed',
              'tensorrt': trt.__version__, 'gpu': torch.cuda.get_device_name(),
              'results': results, 'full_model_validated': False, 'Jetson_validated': False}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
