#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Actual tokenizer/mmap and same-KV split-prefill/reset smoke. Requires fresh artifacts."""
import ctypes
import json
import math
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_config import check_config


def main():
    cfg = Path(os.environ.get('COSYVOICE_CONFIG', ROOT / 'config/runtime.json')).resolve()
    files = check_config(cfg)
    texts = ['你好，今天天气很好。', 'English 123!', '混合 UTF-8 文本']
    encoded = json.loads(subprocess.check_output(
        [str(ROOT / 'build/bin/tokenize'), str(cfg), str(ROOT)],
        input=json.dumps(texts) + '\n', text=True))
    if len(encoded) != len(texts) or any(not x or any(not 0 <= t < 151643 for t in x) for x in encoded):
        raise RuntimeError('Tokenizer output invalid')
    cuda = ctypes.CDLL('libcudart.so.12')
    edge_plugin = ctypes.CDLL(files['plugin'], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    bridge = ctypes.CDLL(str(ROOT / 'build/lib/libcosyEdgeAppend.so'))
    ptr = ctypes.c_void_p
    bridge.cvCreate.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ptr]
    bridge.cvCreate.restype = ptr
    bridge.cvError.restype = ctypes.c_char_p
    bridge.cvSessionStart.argtypes = [ptr, ptr]
    bridge.cvAppendEmbeddings.argtypes = [ptr, ptr, ctypes.c_int, ptr, ptr]
    bridge.cvSessionLength.argtypes = [ptr, ptr]
    bridge.cvDestroy.argtypes = [ptr]
    cuda.cudaMalloc.argtypes = [ctypes.POINTER(ptr), ctypes.c_size_t]
    cuda.cudaMemcpy.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_int]
    cuda.cudaFree.argtypes = [ptr]
    cuda.cudaStreamCreate.argtypes = [ctypes.POINTER(ptr)]
    cuda.cudaStreamDestroy.argtypes = [ptr]
    cuda.cudaStreamSynchronize.argtypes = [ptr]
    stream = ptr()
    gpu_in = ptr()
    gpu_out = ptr()
    handle = None

    def ck(code):
        if code:
            raise RuntimeError(f'CUDA error {code}')

    def cv(code):
        if code:
            raise RuntimeError(bridge.cvError().decode())

    try:
        ck(cuda.cudaStreamCreate(ctypes.byref(stream)))
        ck(cuda.cudaMalloc(ctypes.byref(gpu_in), 4 * 896 * 2))
        ck(cuda.cudaMalloc(ctypes.byref(gpu_out), 6564 * 4))
        meta = json.loads(Path(files['aux_json']).read_text())['tensors']
        with Path(files['aux_bin']).open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            for item in meta.values():
                if item['offset'] + item['nbytes'] > len(mapped):
                    raise RuntimeError('mmap extent mismatch')
            tensor = meta['llm.model.model.embed_tokens.weight']
            ids = (encoded[0] + encoded[1])[:4]
            if len(ids) != 4:
                raise RuntimeError('Insufficient token fixture')
            rows = [mapped[tensor['offset'] + t * 1792:tensor['offset'] + (t + 1) * 1792] for t in ids]
        handle = bridge.cvCreate(files['edge_engine'].encode(), files['edge_config'].encode(), stream)
        if not handle:
            raise RuntimeError(bridge.cvError().decode())

        def append(data):
            host = ctypes.create_string_buffer(data)
            ck(cuda.cudaMemcpy(gpu_in, host, len(data), 1))
            cv(bridge.cvAppendEmbeddings(handle, gpu_in, len(data) // 1792, gpu_out, stream))
            out = (ctypes.c_float * 6564)()
            ck(cuda.cudaMemcpy(out, gpu_out, 6564 * 4, 2))
            values = list(out)
            if not all(math.isfinite(x) for x in values):
                raise RuntimeError('Nonfinite append logits')
            return values

        cv(bridge.cvSessionStart(handle, stream))
        whole = append(b''.join(rows))
        if bridge.cvSessionLength(handle, stream) != 4:
            raise RuntimeError('Whole prefill KV length mismatch')
        cv(bridge.cvSessionStart(handle, stream))
        if bridge.cvSessionLength(handle, stream) != 0:
            raise RuntimeError('Reset did not clear KV length')
        append(b''.join(rows[:2]))
        append(rows[2])
        split = append(rows[3])
        if bridge.cvSessionLength(handle, stream) != 4:
            raise RuntimeError('Split same-KV append length mismatch')
        worst = max(abs(a - b) for a, b in zip(whole, split))
        if any(abs(a - b) > .2 + .03 * abs(a) for a, b in zip(whole, split)):
            raise RuntimeError(f'Split prefill/decode logits differ excessively: {worst}')
        report = {'passed': True, 'tokenizer': encoded, 'mmap': True, 'kv_whole': 4,
                  'kv_split': 4, 'reset': 0, 'max_abs_logits': worst,
                  'tolerance': {'atol': .2, 'rtol': .03}, 'finite': True,
                  'note': 'Current-build whole vs split append, not old-engine numerical regression'}
        (ROOT / 'results').mkdir(exist_ok=True)
        (ROOT / 'results/native-smoke.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    finally:
        if handle:
            bridge.cvDestroy(handle)
        if gpu_in:
            cuda.cudaFree(gpu_in)
        if gpu_out:
            cuda.cudaFree(gpu_out)
        if stream:
            cuda.cudaStreamDestroy(stream)


if __name__ == '__main__':
    main()
