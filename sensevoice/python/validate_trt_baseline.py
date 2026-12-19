"""Validate a plugin-free floating TensorRT control in separate existing envs.

prepare/score use the SenseVoice env; execute uses the existing TensorRT env.
CUDA buffers/stream are managed directly, no PyTorch inference in execute.
"""
import argparse
import ctypes
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    result = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    if not result or len({r['id'] for r in result}) != len(result):
        raise ValueError('Empty or duplicate manifest IDs')
    return result


def prepare(args):
    import torch
    from model_adapter import features, load_model
    if args.output.exists():
        raise FileExistsError('Use a new feature directory')
    model, frontend, _, _ = load_model(args.model, 'cpu', precision='fp32')
    del model
    args.output.mkdir(parents=True)
    output = []
    for i, row in enumerate(rows(args.manifest)):
        x, lengths = features(row['wav'], frontend)
        name = f'{i:04d}.npy'
        np.save(args.output / name, x.numpy())
        output.append({**row, 'features': name, 'feature_frames': int(lengths[0]),
                       'feature_sha256': digest(args.output / name)})
    (args.output / 'manifest.json').write_text(json.dumps({
        'manifest_sha256': digest(args.manifest), 'rows': output,
        'language': 3, 'textnorm': 15, 'dither': 0.0}, ensure_ascii=False, indent=2) + '\n')
    print(f'Prepared {len(output)} utterances')


class Cuda:
    def __init__(self):
        self.lib = ctypes.CDLL('libcudart.so.12')
        signatures = {
            'cudaMalloc': ([ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int),
            'cudaFree': ([ctypes.c_void_p], ctypes.c_int),
            'cudaMemcpy': ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], ctypes.c_int),
            'cudaStreamCreate': ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
            'cudaStreamSynchronize': ([ctypes.c_void_p], ctypes.c_int),
            'cudaStreamDestroy': ([ctypes.c_void_p], ctypes.c_int),
        }
        for name, (inputs, output) in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = inputs, output
        self.stream = ctypes.c_void_p()
        self.pointers = []
        self.check(self.lib.cudaStreamCreate(ctypes.byref(self.stream)))

    @staticmethod
    def check(status):
        if status != 0:
            raise RuntimeError(f'CUDA runtime error {status}')

    def allocate(self, size):
        if size < 1:
            raise ValueError('Cannot allocate empty device buffer')
        pointer = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(pointer), size))
        self.pointers.append(pointer)
        return pointer

    def close(self):
        # Wait before freeing addresses potentially still referenced by enqueue.
        self.lib.cudaStreamSynchronize(self.stream)
        for pointer in self.pointers:
            self.lib.cudaFree(pointer)
        self.pointers = []
        self.lib.cudaStreamDestroy(self.stream)


def execute(args):
    import tensorrt as trt
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite runtime results')
    manifest = json.loads((args.features / 'manifest.json').read_text())
    if args.plugin:
        plugin_handle = ctypes.CDLL(str(args.plugin.resolve()), mode=ctypes.RTLD_GLOBAL)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(args.engine.read_bytes())
    if engine is None:
        raise RuntimeError('Cannot deserialize engine')
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError('Cannot create execution context')
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outputs = [n for n in names if n not in inputs]
    if set(inputs) != {'speech', 'speech_lengths', 'language', 'textnorm'} or len(outputs) != 2:
        raise ValueError('Unexpected model I/O contract')
    maximum = tuple(engine.get_tensor_profile_shape('speech', 0)[2])
    if not context.set_input_shape('speech', maximum):
        raise RuntimeError('Cannot select maximum speech profile')
    dtypes = {trt.float32: np.float32, trt.float16: np.float16,
              trt.int32: np.int32, trt.int64: np.int64}
    descriptors = {}
    def numpy_storage(name):
        dtype = engine.get_tensor_dtype(name)
        return np.uint16 if dtype == trt.bfloat16 else dtypes[dtype]
    cuda = Cuda()
    result = []
    try:
        for name in names:
            shape = tuple(context.get_tensor_shape(name))
            dtype = numpy_storage(name)
            if any(d < 1 for d in shape):
                raise ValueError(f'Unresolved tensor {name}: {shape}')
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            pointer = cuda.allocate(size)
            if not context.set_tensor_address(name, pointer.value):
                raise RuntimeError(f'Cannot bind {name}')
            descriptors[name] = {'dtype': dtype, 'size': size, 'pointer': pointer}
        for index, row in enumerate(manifest['rows']):
            path = args.features / row['features']
            if digest(path) != row['feature_sha256']:
                raise ValueError('Feature cache hash mismatch')
            speech = np.ascontiguousarray(np.load(path, allow_pickle=False), dtype=np.float32)
            frames = speech.shape[1]
            if speech.shape != (1, frames, 560) or not 1 <= frames <= maximum[1] or not np.isfinite(speech).all():
                raise ValueError('Invalid feature shape/value')
            if not context.set_input_shape('speech', speech.shape):
                raise RuntimeError('Input shape rejected')
            arrays = {'speech': speech, 'speech_lengths': np.array([frames], np.int32),
                      'language': np.array([manifest['language']], np.int32),
                      'textnorm': np.array([manifest['textnorm']], np.int32)}
            for name, array in arrays.items():
                d = descriptors[name]
                if array.dtype != d['dtype'] or array.nbytes > d['size']:
                    raise ValueError('Input buffer type/size mismatch')
                cuda.check(cuda.lib.cudaMemcpy(d['pointer'], ctypes.c_void_p(array.ctypes.data), array.nbytes, 1))
            start = time.perf_counter()
            if not context.execute_async_v3(cuda.stream.value):
                raise RuntimeError('enqueueV3 failed')
            cuda.check(cuda.lib.cudaStreamSynchronize(cuda.stream))
            elapsed = time.perf_counter() - start
            values = {}
            for name in outputs:
                d = descriptors[name]
                array = np.empty(tuple(context.get_tensor_shape(name)), dtype=d['dtype'])
                if array.nbytes > d['size']:
                    raise ValueError('Output exceeds allocated maximum')
                cuda.check(cuda.lib.cudaMemcpy(ctypes.c_void_p(array.ctypes.data), d['pointer'], array.nbytes, 2))
                values[name] = array
            logits_name = next(name for name, value in values.items() if value.ndim == 3)
            logits = values[logits_name]
            if engine.get_tensor_dtype(logits_name) == trt.bfloat16:
                logits = (logits.astype(np.uint32) << 16).view(np.float32)
            lengths = next(v for v in values.values() if v.ndim == 1)
            if lengths.shape != (1,) or int(lengths[0]) != frames + 4:
                raise ValueError('Incorrect valid output length')
            valid = logits[0, :int(lengths[0])]
            if not np.isfinite(valid).all():
                raise FloatingPointError(f'Nonfinite logits for {row["id"]}')
            best = valid.argmax(-1)
            collapsed = best[np.concatenate(([True], best[1:] != best[:-1]))]
            ids = [int(i) for i in collapsed if i != 0]
            result.append({'id': row['id'], 'token_ids': ids,
                           'inference_seconds': elapsed, 'feature_frames': frames})
            print(json.dumps({'index': index, 'id': row['id'], 'seconds': elapsed}), flush=True)
    finally:
        # Destroy TRT execution context before its externally owned buffers.
        del context
        cuda.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(r) + '\n' for r in result))
    summary = {'status': 'TRT_execution_passed_CER_pending',
               'engine_sha256': digest(args.engine), 'manifest_sha256': manifest['manifest_sha256'],
               'utterances': len(result), 'finite_logits_checked': True, 'tensorrt': trt.__version__,
               'custom_plugin': bool(args.plugin), 'quantized': bool(args.plugin),
               'plugin_sha256': digest(args.plugin) if args.plugin else None,
               'timing_caveat': 'No warmup exclusion; correctness check, not performance benchmark'}
    args.output.with_suffix('.runtime.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def score_results(args):
    import sentencepiece as spm
    from evaluate import score
    manifest = rows(args.manifest)
    hypotheses = rows(args.ids)
    by_id = {r['id']: r for r in hypotheses}
    if set(by_id) != {r['id'] for r in manifest}:
        raise ValueError('Different manifest and hypothesis IDs')
    runtime = json.loads(args.ids.with_suffix('.runtime.json').read_text())
    if runtime['manifest_sha256'] != digest(args.manifest) or not runtime['finite_logits_checked']:
        raise ValueError('Mismatched runtime manifest')
    sp = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    results = []
    for row in manifest:
        hyp = by_id[row['id']]
        if any(not isinstance(i, int) or i < 0 or i >= sp.get_piece_size() for i in hyp['token_ids']):
            raise ValueError('Invalid token ID')
        results.append({**hyp, 'reference': row['text'], 'text': sp.decode(hyp['token_ids'])})
    summary = {**score(results), 'engine_sha256': runtime['engine_sha256'],
               'backend': ('TensorRT_FFN_W4BF16_plugin' if runtime.get('custom_plugin')
                           else 'TensorRT_plugin_free_floating_baseline_NOT_W4A16'),
               'manifest_sha256': digest(args.manifest), 'finite_logits_checked': True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in results))
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--model', type=Path, required=True)
    prep.add_argument('--manifest', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('execute')
    run.add_argument('--engine', type=Path, required=True)
    run.add_argument('--features', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--plugin', type=Path, help='Explicit FFN W4BF16 plugin, otherwise no custom plugin loaded')
    scoring = sub.add_parser('score')
    scoring.add_argument('--ids', type=Path, required=True)
    scoring.add_argument('--manifest', type=Path, required=True)
    scoring.add_argument('--bpe-model', type=Path, required=True)
    scoring.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    {'prepare': prepare, 'execute': execute, 'score': score_results}[args.command](args)


if __name__ == '__main__':
    main()
