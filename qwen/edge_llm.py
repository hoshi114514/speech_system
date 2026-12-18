# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Persistent experimental Qwen runtime with bounded conversations and active KV reuse."""

import importlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time

_ROOT = Path(__file__).resolve().parent
_SDK = Path(os.environ.get("EDGELLM_SDK_DIR", str(_ROOT / "sdk")))
DEFAULT_MODEL_DIR = Path(os.environ.get("EDGELLM_MODEL_DIR", str(_ROOT.parent / "models/qwen/llm")))
DEFAULT_PERSONA_PATH = _ROOT / "persona.md"


def _load_binding():
    os.environ.setdefault("EDGELLM_MMAP_EMBEDDING", "1")
    os.environ["EDGELLM_PLUGIN_PATH"] = os.environ.get(
        "QWEN_PLUGIN_PATH", str(_ROOT / "build/pristine-libs/libNvInfer_edgellm_plugin.so"))
    binding_dir = Path(os.environ.get("QWEN_BINDING_DIR", str(_ROOT / "build/qwen-owned")))
    if str(binding_dir) not in sys.path:
        sys.path.insert(0, str(binding_dir))
    try:
        return importlib.import_module("_qwen_runtime")
    except ImportError as exc:
        raise ImportError(
            "Cannot load the native Qwen runtime. Build on the target with "
            "./build_owned_runtime.sh using the same PYTHON executable as ./run_chat.sh. "
            f"SDK={_SDK}, binding_dir={binding_dir}. Check TensorRT/CUDA "
            f"LD_LIBRARY_PATH and Python ABI. Original error: {exc}"
        ) from exc


class Conversation:
    """One model-owned conversation; allocate one per client, never per request ID."""
    def __init__(self, owner):
        self._owner = owner
        self._turns = []


class EdgeLLM:
    """One engine/active GPU KV allocation; default history is local to this instance.

    Use new_session() for independent clients, history=False for independent calls.
    Only successful EOS replies are committed. Persona is immutable: create a new
    model to change it. Active KV reuse is batch-one, vanilla text/full-attention
    only. Session switches reuse exact common tokens, not another user's messages.
    """
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, persona_path=DEFAULT_PERSONA_PATH,
                 *, capture_cuda_graph=True, cache_persona=True, history=True):
        self._lock = threading.Lock()
        self._runtime = None
        self._history_enabled = bool(history)
        self._default_session = Conversation(self)
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.persona_path = Path(persona_path).expanduser().resolve() if persona_path else None
        self._persona = self.persona_path.read_text(encoding="utf-8") if self.persona_path else ""
        with (self.model_dir / "config.json").open(encoding="utf-8") as handle:
            config = json.load(handle)
        self.max_input_tokens = config["builder_config"]["max_input_len"]
        self.max_context_tokens = config["builder_config"]["max_kv_cache_capacity"]
        self._binding = _load_binding()
        self._runtime = self._binding.LLMRuntime(str(self.model_dir))
        self.cache_persona = bool(cache_persona)
        self.persona_cache_tokens = 0
        self.persona_cache_gpu_bytes = 0
        self.persona_warmup_seconds = 0.0
        self.last_prefill_metrics = {"reused_tokens": 0, "computed_tokens": 0}
        try:
            if capture_cuda_graph and not self._runtime.capture_decoding_cuda_graph():
                raise RuntimeError("CUDA Graph capture failed")
            self._runtime.enable_active_cache(self.cache_persona)
            if self.cache_persona and self._persona:
                start = time.perf_counter()
                self.persona_cache_tokens, self.persona_cache_gpu_bytes = self._runtime.prewarm_system_message(self._persona)
                self.persona_warmup_seconds = time.perf_counter() - start
                logging.getLogger(__name__).info(
                    "Persona active KV warmed: tokens=%d seconds=%.3f additional_snapshot_gpu_bytes=%d",
                    self.persona_cache_tokens, self.persona_warmup_seconds, self.persona_cache_gpu_bytes)
        except BaseException:
            self.close()
            raise
        self.load_count = 1
        self.generation_count = 0
        self.last_output_tokens = 0

    def new_session(self):
        return Conversation(self)

    def _session(self, history):
        if history is False or (history is None and not self._history_enabled):
            return None
        if history is None or history is True:
            return self._default_session
        if not isinstance(history, Conversation) or history._owner is not self:
            raise ValueError("history must be a session created by this model")
        return history

    def reset(self, session=None):
        """Clear committed text history; valid exact-prefix KV can still be reused."""
        with self._lock:
            target = self._session(True if session is None else session)
            if target is not None:
                target._turns.clear()

    clear_history = reset

    def _validate(self, text, temperature, top_p, top_k, max_new_tokens):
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

    def _prepare(self, text, history, max_new_tokens, **sampling):
        if self._runtime is None:
            raise RuntimeError("EdgeLLM is closed")
        session = self._session(history)
        turns = list(session._turns) if session else []
        while True:
            messages = []
            if self._persona:
                messages.append(self._binding.create_text_message("system", self._persona))
            for user, assistant in turns:
                messages.extend((self._binding.create_text_message("user", user),
                                 self._binding.create_text_message("assistant", assistant)))
            messages.append(self._binding.create_text_message("user", text))
            tokens = self._runtime.count_input_tokens(messages)
            if tokens <= self.max_input_tokens and tokens + max_new_tokens <= self.max_context_tokens:
                break
            if not turns:
                raise ValueError("Current message plus fixed system prompt and requested output exceeds token budget")
            turns.pop(0)
        request = self._binding.create_generation_request(
            [messages], max_generate_length=max_new_tokens, **sampling)
        return request, session, turns

    def _complete(self, response, session, turns, text, commit):
        self.generation_count += 1
        self.last_output_tokens = len(response.output_ids[0])
        reused, computed = self._runtime.get_last_prefill_tokens()
        self.last_prefill_metrics = {"reused_tokens": reused, "computed_tokens": computed}
        if commit and session is not None and response.finish_reasons[0] == self._binding.FinishReason.END_ID:
            session._turns = turns + [(text, response.output_texts[0])]

    def generate(self, text, *, temperature=0.7, top_p=0.9, top_k=50,
                 max_new_tokens=256, history=None):
        self._validate(text, temperature, top_p, top_k, max_new_tokens)
        with self._lock:
            request, session, turns = self._prepare(text, history, max_new_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k)
            response = self._runtime.handle_request(request)
            self._complete(response, session, turns, text, True)
            return response.output_texts[0]

    def stream_generate(self, text, *, temperature=0.7, top_p=0.9, top_k=50,
                        max_new_tokens=256, cancel_event=None, history=None):
        """Yield native chunks; close on early exit. A closed/cancelled iterator never commits."""
        self._validate(text, temperature, top_p, top_k, max_new_tokens)
        with self._lock:
            request, session, turns = self._prepare(text, history, max_new_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k)
            channel = self._binding.StreamChannel.create()
            request.stream_channels = [channel]
            done = threading.Event()
            result, errors = [], []
            delivered_eos = False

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
                            delivered_eos = chunk.reason == self._binding.FinishReason.END_ID
                            break
                    elif done.is_set():
                        if errors:
                            raise errors[0]
                        raise RuntimeError("Native stream ended without a terminal chunk")
            finally:
                channel.cancel()
                worker.join()
                if result:
                    self._complete(result[0], session, turns, text,
                        delivered_eos and not (cancel_event is not None and cancel_event.is_set()))
            if errors:
                raise errors[0]

    def close(self):
        with self._lock:
            self._runtime = None
            self._default_session._turns.clear()

    def __enter__(self):
        if self._runtime is None:
            raise RuntimeError("EdgeLLM is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
