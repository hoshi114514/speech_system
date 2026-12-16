# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent, in-process TensorRT Edge-LLM text generation.

Run with the Python/environment selected by run_chat.sh. No HTTP, subprocess,
request files, or implicit conversation history are used by this module.
"""

import importlib
import json
import math
import os
from pathlib import Path
import sys
import threading

_ROOT = Path(__file__).resolve().parent
_SDK = Path(os.environ.get("EDGELLM_SDK_DIR", str(_ROOT / "sdk")))
_BUILD = Path(os.environ.get("EDGELLM_BUILD_DIR", str(_ROOT / "build/orin")))
DEFAULT_MODEL_DIR = Path(os.environ.get("EDGELLM_MODEL_DIR", str(_ROOT / "engines/orin")))
DEFAULT_PERSONA_PATH = _ROOT / "persona.md"


def _load_binding():
    # These must be set before loading the native runtime and constructing engines.
    os.environ.setdefault("EDGELLM_MMAP_EMBEDDING", "1")
    default_plugin = (_ROOT / "build/pristine-libs" if os.environ.get("QWEN_RUNTIME_BACKEND", "owned") == "owned" else _BUILD)
    os.environ.setdefault("EDGELLM_PLUGIN_PATH", str(default_plugin / "libNvInfer_edgellm_plugin.so"))
    backend = os.environ.get("QWEN_RUNTIME_BACKEND", "owned")
    if backend not in ("owned", "legacy"):
        raise ValueError("QWEN_RUNTIME_BACKEND must be owned or legacy")
    default_dir = _ROOT / "build/qwen-owned" if backend == "owned" else _BUILD / "pybind"
    binding_dir = Path(os.environ.get("QWEN_BINDING_DIR" if backend == "owned" else "EDGELLM_BINDING_DIR", str(default_dir)))
    if str(binding_dir) not in sys.path:
        sys.path.insert(0, str(binding_dir))
    try:
        return importlib.import_module("_qwen_runtime" if backend == "owned" else "_edgellm_runtime")
    except ImportError as exc:
        raise ImportError(
            "Cannot load the native Edge-LLM binding. Build on the target with "
            "./build_runtime.sh using the same PYTHON executable as ./run_chat.sh. "
            f"SDK={_SDK}, binding_dir={binding_dir}. Check TensorRT/CUDA "
            f"LD_LIBRARY_PATH and Python ABI. Original error: {exc}"
        ) from exc


class EdgeLLM:
    """Load one engine once; generate independent persona + user responses.

    Keep this object alive for the TTS pipeline. Calls are serialized because the
    native runtime reuses CUDA buffers. close() releases the runtime; use a with
    block for deterministic cleanup. The native tokenizer checks input length
    against the engine's max_input_len, including persona and chat-template tokens.
    """

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, persona_path=DEFAULT_PERSONA_PATH,
                 *, capture_cuda_graph=True):
        self._lock = threading.Lock()
        self._runtime = None
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.persona_path = Path(persona_path).expanduser().resolve() if persona_path else None
        self._persona = self.persona_path.read_text(encoding="utf-8") if self.persona_path else ""
        with (self.model_dir / "config.json").open(encoding="utf-8") as handle:
            config = json.load(handle)
        self.max_input_tokens = config["builder_config"]["max_input_len"]
        self.max_context_tokens = config["builder_config"]["max_kv_cache_capacity"]
        self._binding = _load_binding()
        self._runtime = self._binding.LLMRuntime(str(self.model_dir))
        try:
            if capture_cuda_graph:
                if not self._runtime.capture_decoding_cuda_graph():
                    raise RuntimeError("CUDA Graph capture failed")
        except BaseException:
            self.close()
            raise
        self.load_count = 1
        self.generation_count = 0
        self.last_output_tokens = 0

    def generate(self, text, *, temperature=0.7, top_p=0.9, top_k=50,
                 max_new_tokens=256):
        """Return generated text; no state from earlier calls is included.

        temperature must be positive; use top_k=1 for greedy-style generation.
        Output is capped by max_new_tokens and available engine context capacity.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        for name, value, upper in (("temperature", temperature, 10), ("top_p", top_p, 1)):
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not math.isfinite(value) or not 0 < value <= upper):
                raise ValueError(f"{name} must be finite and in (0, {upper}]")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 1024:
            raise ValueError("top_k must be an integer in [1, 1024]")
        if (isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int)
                or not 1 <= max_new_tokens <= self.max_context_tokens):
            raise ValueError(f"max_new_tokens must be an integer in [1, {self.max_context_tokens}]")
        with self._lock:
            if self._runtime is None:
                raise RuntimeError("EdgeLLM is closed")
            messages = []
            if self._persona:
                messages.append(self._binding.create_text_message("system", self._persona))
            messages.append(self._binding.create_text_message("user", text))
            request = self._binding.create_generation_request(
                [messages], temperature=temperature, top_p=top_p, top_k=top_k,
                max_generate_length=max_new_tokens)
            response = self._runtime.handle_request(request)
            self.generation_count += 1
            self.last_output_tokens = len(response.output_ids[0])
            return response.output_texts[0]

    def stream_generate(self, text, *, temperature=0.7, top_p=0.9, top_k=50,
                        max_new_tokens=256, cancel_event=None):
        """Yield native StreamChunk objects, including the terminal finish reason.

        Text is decoded incrementally by the native UTF-8 decoder, never by
        decoding reduced-vocabulary IDs in Python. Close the iterator on early
        exit; cancellation waits for the CUDA owner before releasing the lock.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        for name, value, upper in (("temperature", temperature, 10), ("top_p", top_p, 1)):
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not math.isfinite(value) or not 0 < value <= upper):
                raise ValueError(f"{name} must be finite and in (0, {upper}]")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 1024:
            raise ValueError("top_k must be an integer in [1, 1024]")
        if (isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int)
                or not 1 <= max_new_tokens <= self.max_context_tokens):
            raise ValueError(f"max_new_tokens must be an integer in [1, {self.max_context_tokens}]")
        with self._lock:
            if self._runtime is None:
                raise RuntimeError("EdgeLLM is closed")
            channel = self._binding.StreamChannel.create()
            messages = []
            if self._persona:
                messages.append(self._binding.create_text_message("system", self._persona))
            messages.append(self._binding.create_text_message("user", text))
            request = self._binding.create_generation_request(
                [messages], temperature=temperature, top_p=top_p, top_k=top_k,
                max_generate_length=max_new_tokens)
            request.stream_channels = [channel]
            done = threading.Event()
            result = []
            errors = []

            def run():
                try:
                    result.append(self._runtime.handle_request(request))
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    done.set()

            worker = threading.Thread(target=run, name="edgellm-native")
            worker.start()
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        channel.cancel()
                        break
                    chunk = channel.wait_pop(50)
                    if chunk is not None:
                        yield chunk
                        if chunk.finished:
                            break
                    elif done.is_set():
                        if errors:
                            raise errors[0]
                        raise RuntimeError("Native stream ended without a terminal chunk")
            finally:
                channel.cancel()
                worker.join()
                if result:
                    self.generation_count += 1
                    self.last_output_tokens = len(result[0].output_ids[0])
            if errors:
                raise errors[0]

    def close(self):
        """Release model and CUDA resources, safely and idempotently."""
        with self._lock:
            self._runtime = None

    def __enter__(self):
        if self._runtime is None:
            raise RuntimeError("EdgeLLM is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
