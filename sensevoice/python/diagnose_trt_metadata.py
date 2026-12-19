"""Read TensorRT-inferred tensor metadata without building an engine."""
import argparse
import ctypes
import json
from pathlib import Path
import tensorrt as trt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', type=Path, required=True)
    p.add_argument('--plugin', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    lib = ctypes.CDLL(str(args.plugin.resolve()), mode=ctypes.RTLD_GLOBAL)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(args.onnx.resolve())):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    types = {trt.float32: 1, trt.float16: 10, trt.bfloat16: 16,
             trt.int8: 3, trt.int32: 6, trt.int64: 7, trt.bool: 9}
    tensors = {}
    def save(t):
        if t is not None:
            tensors[t.name] = {'dtype': types[t.dtype], 'shape': list(t.shape),
                               'shape_tensor': t.is_shape_tensor}
    for i in range(net.num_inputs): save(net.get_input(i))
    for i in range(net.num_layers):
        layer = net.get_layer(i)
        for j in range(layer.num_inputs): save(layer.get_input(j))
        for j in range(layer.num_outputs): save(layer.get_output(j))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'tensors': tensors, 'layers': net.num_layers,
                                     'TRT_version': trt.__version__}, indent=2) + '\n')
    print('Parsed', net.num_layers, 'layers;', len(tensors), 'tensor descriptors; no engine build')


if __name__ == '__main__': main()
