"""Build strongly typed floating or explicit AWQ FFN INT4/BF16 TensorRT engines.

No plugin is loaded by default. The FFN plugin requires an explicit path and
node-count gate. Strong typing preserves ONNX BF16/FP32 boundaries; no weakly
typed FP16/BF16 flags are enabled. Engines must be rebuilt on the target GPU.
"""
import argparse
import ctypes
import datetime
import hashlib
import json
from pathlib import Path

import onnx
import tensorrt as trt


class RecordingLogger(trt.ILogger):
    def __init__(self):
        super().__init__()
        self.errors = []

    def log(self, severity, message):
        if severity in (trt.ILogger.Severity.ERROR, trt.ILogger.Severity.INTERNAL_ERROR):
            self.errors.append(str(message))
        if severity <= trt.ILogger.Severity.INFO:
            print(f'[TRT {severity}] {message}', flush=True)


def gpu_identity():
    # Driver query avoids importing Torch or loading another CUDA runtime.
    driver = ctypes.CDLL('libcuda.so.1')
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    driver.cuDeviceComputeCapability.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    if driver.cuInit(0) != 0:
        raise RuntimeError('Cannot initialize CUDA driver')
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    if (driver.cuDeviceGet(ctypes.byref(device), 0) != 0 or
            driver.cuDeviceGetName(name, len(name), device) != 0 or
            driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device) != 0):
        raise RuntimeError('Cannot query CUDA build device')
    return {'name': name.value.decode(), 'compute_capability': [major.value, minor.value]}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 ** 2), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--max-frames', type=int, default=480)
    parser.add_argument('--workspace-mib', type=int, default=256)
    parser.add_argument('--optimization-level', type=int, choices=range(6), default=0)
    parser.add_argument('--ffn-w4bf16-plugin', type=Path,
                        help='Explicitly allow only SenseVoice FFN W4BF16 custom nodes')
    parser.add_argument('--expected-ffn-nodes', type=int, choices=[139, 140], default=139,
                        help='AWQ protected scope has 139; historical RTN experiment has 140')
    args = parser.parse_args()
    if args.engine.exists() or args.engine.with_suffix('.build.json').exists():
        raise FileExistsError('Use a new engine/report destination')
    if args.max_frames < 128 or args.max_frames > 512 or args.workspace_mib < 1:
        parser.error('Expected 128<=max-frames<=512 and positive workspace')
    graph = onnx.load(str(args.onnx))
    onnx.checker.check_model(graph)
    custom = sorted({n.domain for n in graph.graph.node if n.domain not in ('', 'ai.onnx')})
    if args.ffn_w4bf16_plugin:
        plugins = [n for n in graph.graph.node if n.domain == 'trt.plugins' and n.op_type == 'SenseVoiceFfnW4BF16Gemm']
        if custom != ['trt.plugins'] or len(plugins) != args.expected_ffn_nodes or any(
                n.domain not in ('', 'ai.onnx') and n not in plugins for n in graph.graph.node):
            raise ValueError(f'Expected exactly {args.expected_ffn_nodes} FFN W4BF16 custom nodes and no other custom ops')
        plugin_handle = ctypes.CDLL(str(args.ffn_w4bf16_plugin.resolve()), mode=ctypes.RTLD_GLOBAL)
    elif custom:
        raise ValueError(f'Baseline must not contain custom operators: {custom}')
    del graph
    logger = RecordingLogger()
    device_info = gpu_identity()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    importer = trt.OnnxParser(network, logger)
    args.engine.parent.mkdir(parents=True, exist_ok=True)
    report = {'purpose': ('FFN_W4BF16' if args.ffn_w4bf16_plugin else 'floating_control_NOT_W4A16'),
              'tensorrt': trt.__version__, 'gpu': device_info,
              'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'status': 'parsing',
              'expected_plugin_nodes': args.expected_ffn_nodes if args.ffn_w4bf16_plugin else 0,
              'onnx_sha256': digest(args.onnx), 'strongly_typed': True,
              'custom_plugins_loaded': bool(args.ffn_w4bf16_plugin),
              'plugin_sha256': digest(args.ffn_w4bf16_plugin) if args.ffn_w4bf16_plugin else None,
              'speech_profile': [1, 128, args.max_frames],
              'workspace_mib': args.workspace_mib, 'optimization_level': args.optimization_level}
    def save():
        report['updated_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        args.engine.with_suffix('.build.json').write_text(json.dumps(report, indent=2) + '\n')
    save()
    if not importer.parse_from_file(str(args.onnx.resolve())):
        report.update(status='parse_failed', errors=[str(importer.get_error(i)) for i in range(importer.num_errors)])
        save()
        raise RuntimeError(report['errors'])
    expected_inputs = {'speech': (trt.float32, (1, -1, 560)),
                       'speech_lengths': (trt.int32, (1,)),
                       'language': (trt.int32, (1,)), 'textnorm': (trt.int32, (1,))}
    if network.num_inputs != len(expected_inputs):
        raise ValueError('Unexpected input count')
    for i in range(network.num_inputs):
        t = network.get_input(i)
        if t.name not in expected_inputs or (t.dtype, tuple(t.shape)) != expected_inputs[t.name]:
            raise ValueError(f'Unexpected input {t.name}: {t.dtype} {t.shape}')
    if args.ffn_w4bf16_plugin:
        parsed_plugins = [network.get_layer(i) for i in range(network.num_layers)
                          if network.get_layer(i).type == trt.LayerType.PLUGIN_V3]
        if len(parsed_plugins) != args.expected_ffn_nodes:
            raise ValueError('Parsed plugin layer count differs from ONNX')
        for layer in parsed_plugins:
            if ([layer.get_input(i).dtype for i in range(3)] != [trt.bfloat16, trt.int8, trt.bfloat16]
                    or layer.get_output(0).dtype != trt.bfloat16):
                raise ValueError('Unexpected BF16/INT4 plugin precision contract')
        report['parsed_plugin_nodes'] = len(parsed_plugins)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mib * 1024 ** 2)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = args.optimization_level
    config.max_aux_streams = 0
    profile = builder.create_optimization_profile()
    profile.set_shape('speech', (1, 1, 560), (1, 128, 560), (1, args.max_frames, 560))
    if not profile or config.add_optimization_profile(profile) < 0:
        raise RuntimeError('Invalid shape profile')
    report['status'] = 'building'
    save()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        report['status'] = 'engine_build_failed'
        report['errors'] = logger.errors
        save()
        raise RuntimeError('TensorRT engine build failed; see captured TensorRT logs')
    args.engine.write_bytes(bytes(plan))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        report['status'] = 'deserialization_failed'
        save()
        raise RuntimeError('Cannot deserialize floating baseline engine')
    report.update(status='built_NOT_inference_verified', engine_bytes=args.engine.stat().st_size,
                  engine_sha256=digest(args.engine), execution_memory_bytes=engine.device_memory_size_v2)
    inspector = engine.create_engine_inspector()
    info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    args.engine.with_suffix('.inspector.json').write_text(info + '\n')
    save()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
