# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""GPU regression test: run once per backend in separate Python processes."""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_llm import EdgeLLM
requests = ["你好，请用一句话介绍自己。", "一加一等于几？", "请写两句关于春天的诗。",
            "请计算17乘以23，只回答最终的阿拉伯数字。"]
results = {"platform": os.environ.get("QWEN_PLATFORM", "auto"), "cuda_graph": True,
           "mmap_embedding": os.environ.get("EDGELLM_MMAP_EMBEDDING"), "timings": []}
load_start = time.monotonic()
with EdgeLLM(args.model, capture_cuda_graph=True, history=False) as llm:
    results["load_and_graph_seconds"] = time.monotonic() - load_start
    results["binding"] = llm._binding.__file__
    mapped_libraries = Path("/proc/self/maps").read_text()
    results["mapped_runtime_files"] = sorted({line.split()[-1] for line in mapped_libraries.splitlines()
                                              if "_qwen_runtime" in line or "libNvInfer_edgellm_plugin" in line
                                              or "embedding.safetensors" in line})
    assert any("embedding.safetensors" in path for path in results["mapped_runtime_files"]), "mmap not active"
    for loop in range(2):
        answers = []
        for text in requests:
            start = time.monotonic()
            answer = llm.generate(text, top_k=1, max_new_tokens=64)
            elapsed = time.monotonic() - start
            answers.append(answer)
            results["timings"].append({"loop": loop, "prompt": text, "answer": answer,
                                      "seconds": elapsed, "tokens": llm.last_output_tokens,
                                      "tokens_per_second": llm.last_output_tokens / elapsed})
        results[str(loop)] = answers
    assert "391" in results["0"][3], "math smoke did not produce expected 391"
    assert any("一" <= char <= "鿿" for char in results["0"][0]), "Chinese smoke failed"
    assert results["0"] == results["1"], "request state leaked between loops"
    start = time.monotonic()
    chunks = []
    for chunk in llm.stream_generate(requests[2], top_k=1, max_new_tokens=64):
        chunk.text.encode("utf-8", errors="strict")
        chunks.append((chunk.text, chunk.finished, time.monotonic()-start))
    assert chunks[-1][1]
    assert any(t and not final for t, final, _ in chunks), "not incremental"
    assert "".join(t for t, _, _ in chunks) == results["0"][2]
    results["stream"] = {"chunks": len(chunks), "first": chunks[0][2], "last": chunks[-1][2]}
    cancel = threading.Event()
    stream = llm.stream_generate("请列出一百种动物并逐一介绍。", top_k=1, max_new_tokens=256, cancel_event=cancel)
    next(stream)
    cancel.set()
    list(stream)
    assert llm.generate(requests[1], top_k=1, max_new_tokens=64) == results["0"][1]
    # Closing a slow consumer must wake a blocked producer at the bounded queue.
    stream = llm.stream_generate("请列出一百种动物并逐一介绍。", top_k=1, max_new_tokens=256)
    next(stream)
    time.sleep(0.5)
    stream.close()
    assert llm.generate(requests[1], top_k=1, max_new_tokens=64) == results["0"][1]
    for text, kwargs in [("", {}), ("x", {"top_k": 0}), ("x", {"temperature": float("nan")}), ("长"*10000, {})]:
        try:
            llm.generate(text, **kwargs)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("invalid input accepted")
    assert llm.generate(requests[1], top_k=1, max_new_tokens=64) == results["0"][1]
    assert llm.load_count == 1, "model was loaded more than once"
    results["load_count"] = llm.load_count
    results["generation_count"] = llm.generation_count
Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n")
print(json.dumps(results, ensure_ascii=False))
