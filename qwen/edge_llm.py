# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Persistent experimental Qwen runtime with bounded conversations and active KV reuse."""

import importlib
from dataclasses import dataclass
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


def _validate_draft_limit(value):
    if type(value) is not int or not 1 <= value <= MAX_DRAFT_TOKENS:
        raise ValueError(f"max_draft_tokens must be an integer in [1, {MAX_DRAFT_TOKENS}]")


# Set before importing this module; the native binding independently enforces it.
_raw_limit = os.environ.get("QWEN_MAX_DRAFT_TOKENS", "100")
if not _raw_limit.isascii() or not _raw_limit.isdecimal() or not 1 <= int(_raw_limit) <= 100:
    raise ValueError("QWEN_MAX_DRAFT_TOKENS must be an integer in [1, 100]")
MAX_DRAFT_TOKENS = int(_raw_limit)
_DEFAULT_RESPONSE_BUDGET = max(64, MAX_DRAFT_TOKENS)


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
            "./build_runtime.sh using the same PYTHON executable as ./run_chat.sh. "
            f"SDK={_SDK}, binding_dir={binding_dir}. Check TensorRT/CUDA "
            f"LD_LIBRARY_PATH and Python ABI. Original error: {exc}"
        ) from exc


@dataclass(frozen=True)
class CandidateDraft:
    """Immutable bounded IDs; never committed to conversation history."""
    owner: object
    session: object
    version: int
    ids: tuple
    text: str


@dataclass(frozen=True)
class VerifiedDraft:
    """Native diagnostics plus bounded updated response IDs for the next ASR stage."""
    diagnostics: object
    next_candidate: object

    def __getattr__(self, name):
        return getattr(self.diagnostics, name)


@dataclass(frozen=True)
class PredGenVerification:
    """Strict verify result: accepted candidate IDs only, never generated IDs."""
    accepted_ids: tuple
    rejected_index: int
    state: object
    diagnostics: object

    def __getattr__(self, name):
        return getattr(self.diagnostics, name)


@dataclass(frozen=True)
class PredGenPrepared:
    """Immutable prepare lease consumed by finalize or a subsequent prepare."""
    owner: object
    session: object
    version: int
    text: str
    turns: tuple
    state: object
    accepted_ids: tuple
    candidate: CandidateDraft

    @property
    def lease(self):
        return self.state.lease

    @property
    def paused(self):
        return self.state.paused

    @property
    def output_tokens_emitted(self):
        return self.state.output_tokens_emitted

    @property
    def remaining_output_tokens(self):
        return max(0, len(self.accepted_ids) - self.output_tokens_emitted)


@dataclass(frozen=True)
class OutputTokenChunk:
    """A consumed slice of prepared output; contains no generated continuation."""
    token_ids: tuple
    text: str
    emitted_tokens: int
    remaining_tokens: int
    reached_eos: bool


@dataclass(frozen=True)
class PreparedCandidate:
    owner: object
    session: object
    version: int
    text: str
    turns: tuple
    state: object
    candidate: CandidateDraft

    @property
    def paused(self):
        return self.state.paused


class VerificationStream:
    """Closeable per-call iterator; result becomes available after full exhaustion."""
    def __init__(self):
        self.result = None
        self._iterator = None

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iterator)

    def close(self):
        self._iterator.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Conversation:
    """One model-owned conversation; allocate one per client, never per request ID."""
    def __init__(self, owner):
        self._owner = owner
        self._turns = []
        self._version = 0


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
                target._version += 1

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
            session._version += 1

    def generate(self, text, *, temperature=0.7, top_p=0.9, top_k=50,
                 max_new_tokens=256, history=None):
        self._validate(text, temperature, top_p, top_k, max_new_tokens)
        with self._lock:
            request, session, turns = self._prepare(text, history, max_new_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k)
            response = self._runtime.handle_request(request)
            self._complete(response, session, turns, text, True)
            return response.output_texts[0]

    def _choice_branch_requests(self, text, history, question, options):
        """Temporary user-message decision branch appended to the current context.

        The base chat context (persona/history/current user) stays intact. Labels
        must be A/B/C and each must resolve to one token at the answer position.
        """
        base, session, turns = self._prepare(text, history, 8, temperature=1., top_p=1., top_k=1)
        content = '\n'.join(['State:', text, '', 'Question: ' + question, 'Options:'] +
            [label + '. ' + option for label, option in zip('ABC', options)] +
            ['Answer with the letter only.'])
        messages = list(base.requests[0].messages) + [self._binding.create_text_message('user', content)]
        if self._runtime.count_input_tokens(messages) > min(self.max_input_tokens, self.max_context_tokens):
            raise ValueError('Temporary decision question exceeds input/KV budget; history was not changed')
        branch = self._binding.create_generation_request([messages], max_generate_length=1,
            temperature=1., top_p=1., top_k=1)
        return base, branch

    def _tone_requests(self, text, history):
        # AnyJev readout.py choice layout, as a NEW user message. Keep the
        # long-context tone prompt separate from Turn/VAD and answer preparation.
        return self._choice_branch_requests(
            text, history,
            '只根据当前文本选择助手回复语气。应使用哪种语气？',
            ('happy，开心明快，适合明确喜讯、祝贺、成功',
             'calm，平静自然，适合普通问答、技术、计算、中性或含糊内容',
             'gentle，温柔低缓安抚，适合难过、失败、失落、丧失或需要安慰'))

    def decide_tone(self, text, *, history=None, diagnostic_full_logits=False, cancel_event=None):
        """One raw A/B/C readout on a temporary chat branch, then exact-prefix rollback.

        Run BEFORE prepare_candidate(text). No sampling, history commit, system
        override, calibration or extra KV snapshot. Prior prepared leases expire.
        Cancellation is cooperative before/after the synchronous single forward.
        """
        self._validate(text, 1., 1., 1, 8)
        start = time.perf_counter()
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('Tone decision cancelled')
            base, branch = self._tone_requests(text, history)
            native = self._runtime.score_choices_branch(branch, base, list('ABC'), diagnostic_full_logits)
            if cancel_event is not None and cancel_event.is_set():
                self._runtime.invalidate_active_cache()
                raise RuntimeError('Tone decision cancelled')
            scores = list(native.scores)
            weights = [math.exp(s-max(scores)) for s in scores]
            index = max(range(3), key=scores.__getitem__)
            self.last_prefill_metrics = {'reused_tokens': native.reused_input_tokens,
                                        'computed_tokens': native.computed_input_tokens}
            return {'label': 'ABC'[index], 'tone': ('happy', 'calm', 'gentle')[index],
                'raw_logits': dict(zip('ABC', scores)),
                'label_mass': native.label_mass,
                'full_output_vocab_probabilities': dict(zip('ABC', native.output_probabilities)),
                'full_output_vocab_ranks': dict(zip('ABC', native.output_ranks)),
                'restricted_option_softmax_not_calibrated': dict(zip('ABC', [w/sum(weights) for w in weights])),
                'reused_tokens': native.reused_input_tokens, 'computed_tokens': native.computed_input_tokens,
                'rollback_prefix_tokens': native.rollback_prefix_tokens,
                'native_synchronized_ms': native.synchronized_seconds*1000,
                'wall_ms': (time.perf_counter()-start)*1000, 'native': native}

    def _backchannel_requests(self, text, history):
        return self._choice_branch_requests(
            text, history,
            '判断用户当前话语是否只是在附和或确认，而不是在问问题、提请求、讲事情或表达感受。',
            ('just acknowledgement，用户只是附和、确认或表示听到了，例如嗯、哦、好的、可以、是的，不需要助手作答',
             'needs response，用户在问问题、提请求、讲事情或表达感受，需要助手回应'))

    def decide_backchannel(self, text, *, history=None, diagnostic_full_logits=False, cancel_event=None):
        """Binary A/B readout on a temporary appended branch: yes = simple backchannel.

        Turn-complete detection remains the external Turn model's job. This only
        helps decide whether a complete turn is a simple acknowledgment that
        should not trigger a full assistant reply. Run BESIDE external turn/VAD,
        before prepare_candidate(text). Heuristic raw readout, not calibrated;
        no history commit or KV snapshot; existing prepared lease becomes stale.
        """
        self._validate(text, 1., 1., 1, 8)
        start = time.perf_counter()
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('Backchannel decision cancelled')
            base, branch = self._backchannel_requests(text, history)
            native = self._runtime.score_choices_branch(branch, base, list('AB'), diagnostic_full_logits)
            if cancel_event is not None and cancel_event.is_set():
                self._runtime.invalidate_active_cache()
                raise RuntimeError('Backchannel decision cancelled')
            scores = list(native.scores)
            weights = [math.exp(s-max(scores)) for s in scores]
            index = max(range(2), key=scores.__getitem__)
            self.last_prefill_metrics = {'reused_tokens': native.reused_input_tokens,
                                        'computed_tokens': native.computed_input_tokens}
            return {'label': 'AB'[index],
                    'is_backchannel': index == 0,
                    'decision': ('backchannel', 'not_backchannel')[index],
                    'raw_logits': dict(zip('AB', scores)),
                    'label_mass': native.label_mass,
                    'full_output_vocab_probabilities': dict(zip('AB', native.output_probabilities)),
                    'full_output_vocab_ranks': dict(zip('AB', native.output_ranks)),
                    'restricted_option_softmax_not_calibrated': dict(zip('AB', [w/sum(weights) for w in weights])),
                    'reused_tokens': native.reused_input_tokens,
                    'computed_tokens': native.computed_input_tokens,
                    'rollback_prefix_tokens': native.rollback_prefix_tokens,
                    'native_synchronized_ms': native.synchronized_seconds*1000,
                    'wall_ms': (time.perf_counter()-start)*1000,
                    'native': native}

    # Strict experimental PredGen API. These are the only new public flow methods;
    # prepare/verify/finalize intentionally keep validation and continuation separate.
    def verify(self, text, candidate, *, accept_top_k=3, history=None, cancel_event=None):
        """Validate candidate IDs only; never samples continuation or emits text."""
        if type(accept_top_k) is not int or accept_top_k not in (3, 5):
            raise ValueError("accept_top_k must be 3 or 5")
        if isinstance(candidate, PredGenPrepared):
            candidate = candidate.candidate
        if not isinstance(candidate, CandidateDraft) or candidate.owner is not self:
            raise ValueError("candidate must be a draft created by this model")
        if not 1 <= len(candidate.ids) <= MAX_DRAFT_TOKENS:
            raise ValueError("candidate exceeds configured draft limit or is empty")
        with self._lock:
            request, session, _ = self._prepare(text, history, len(candidate.ids),
                temperature=1., top_p=1., top_k=1)
            if session is not candidate.session or (session is not None and session._version != candidate.version):
                raise ValueError("candidate belongs to another or changed session")
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Verification cancelled")
            native = self._runtime.verify_draft_only(request, list(candidate.ids), accept_top_k)
            return PredGenVerification(tuple(native.accepted_ids), native.rejected_index,
                native, native)

    def prepare(self, text, verified=None, *, history=None, max_draft_tokens=MAX_DRAFT_TOKENS,
                temperature=0.7, top_p=0.9, top_k=50, cancel_event=None):
        """Prepare/fill bounded IDs, pausing at the budget without terminal state."""
        _validate_draft_limit(max_draft_tokens)
        self._validate(text, temperature, top_p, top_k, max_draft_tokens)
        with self._lock:
            session = self._session(history)
            accepted = ()
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Preparation cancelled")
            if isinstance(verified, PredGenVerification):
                accepted = tuple(verified.accepted_ids)
            elif isinstance(verified, PredGenPrepared):
                accepted = tuple(verified.candidate.ids)
            elif verified is not None:
                raise ValueError("verified must be a result from verify or prepare")
            if len(accepted) > max_draft_tokens:
                raise ValueError("accepted IDs exceed preparation budget")
            # Native initial preparation owns the single generation and leaves
            # its active KV at the budget boundary. Do not generate once in
            # Python and then run a second prepare on the same request.
            request, session, turns = self._prepare(text, history, max_draft_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k)
            state = self._runtime.prepare_candidate(request, list(accepted), 3)
            # prepare_candidate's paused state contains the full bounded response
            # and its active KV; do not substitute only the validation prefix.
            if state.cancelled or (cancel_event is not None and cancel_event.is_set()):
                self._runtime.discard_prepared()
                raise RuntimeError("Preparation cancelled")
            prepared_ids = tuple(state.output_ids)
            if not prepared_ids:
                prepared_ids = tuple(state.accepted_ids)
            draft = CandidateDraft(self, session, session._version if session else 0, prepared_ids, "")
            return PredGenPrepared(self, session, session._version if session else 0, text,
                tuple(turns), state, prepared_ids, draft)

    def output_token(self, prepared, count):
        """Consume and return up to ``count`` prepared tokens, with no model inference.

        The prepared lease stays valid. Repeated calls consume the next token slice;
        finalize() resumes from that cursor and never re-emits an already returned ID.
        """
        if not isinstance(prepared, PredGenPrepared) or prepared.owner is not self:
            raise ValueError("prepared must come from this model")
        if type(count) is not int or not 1 <= count <= MAX_DRAFT_TOKENS:
            raise ValueError(f"count must be an integer in [1, {MAX_DRAFT_TOKENS}]")
        with self._lock:
            if (self._runtime is None or prepared.state.lease != self._runtime.active_lease()
                    or (prepared.session is not None and prepared.session._version != prepared.version)):
                raise ValueError("prepared KV lease/session is stale; explicitly prepare again")
            native = self._runtime.output_prepared_tokens(prepared.state, count)
            return OutputTokenChunk(tuple(native.token_ids), native.text, native.emitted_tokens,
                                    native.remaining_tokens, native.reached_eos)

    def finalize(self, prepared, *, temperature=0.7, top_p=0.9, top_k=50,
                 max_new_tokens=_DEFAULT_RESPONSE_BUDGET, cancel_event=None, commit=True):
        """Resume prepared generation, optionally after a TTS/output_token barrier.

        For an explicit paced flow, call output_token(prepared, count), send that
        text downstream, wait for the consumer's signal, call output_token again
        or finalize. Any token slice already consumed by output_token is not
        replayed by this stream.
        """
        if not isinstance(prepared, PredGenPrepared) or prepared.owner is not self:
            raise ValueError("prepared must come from this model")
        self._validate(prepared.text, temperature, top_p, top_k, max_new_tokens)
        with self._lock:
            if (self._runtime is None or prepared.state.lease != self._runtime.active_lease()
                    or (prepared.session is not None and prepared.session._version != prepared.version)):
                raise ValueError("prepared KV lease/session is stale; explicitly prepare again")
            if max_new_tokens < len(prepared.accepted_ids):
                raise ValueError("max_new_tokens must cover the full prepared output")
        handle = VerificationStream()
        handle._iterator = self._resume_prepared(handle, prepared, max_new_tokens, cancel_event, commit,
                                                 sampling=(temperature, top_p, top_k))
        return handle

    def draft(self, text, *, history=None, max_draft_tokens=MAX_DRAFT_TOKENS):
        """Generate bounded original IDs, with no history commit."""
        _validate_draft_limit(max_draft_tokens)
        self._validate(text, 1., 1., 1, max_draft_tokens)
        with self._lock:
            request, session, _ = self._prepare(text, history, max_draft_tokens,
                temperature=1., top_p=1., top_k=1)
            response = self._runtime.handle_request(request)
            return CandidateDraft(self, session, session._version if session else 0,
                tuple(response.output_ids[0]), response.output_texts[0])

    def verify_draft(self, text, candidate, *, accept_top_k=3, max_new_tokens=_DEFAULT_RESPONSE_BUDGET,
                     history=None, cancel_event=None, commit=True):
        """One causal multi-position prefill under latest text, then greedy AR.

        Top-3/5 prefix acceptance is a heuristic, NOT distribution-preserving
        speculative sampling. Candidate KV from its old prompt is never reused.
        No speculative history is stored. Only successful final EOS is committed.
        """
        self._validate(text, 1., 1., 1, max_new_tokens)
        if type(accept_top_k) is not int or accept_top_k not in (3, 5):
            raise ValueError("accept_top_k must be 3 or 5")
        if not isinstance(candidate, CandidateDraft) or candidate.owner is not self:
            raise ValueError("candidate must be a draft created by this model")
        with self._lock:
            request, session, turns = self._prepare(text, history, max_new_tokens,
                temperature=1., top_p=1., top_k=1)
            if (session is not candidate.session or
                    (session is not None and session._version != candidate.version)):
                raise ValueError("candidate belongs to another or changed session")
            if not 1 <= len(candidate.ids) <= min(MAX_DRAFT_TOKENS, max_new_tokens):
                raise ValueError("candidate exceeds draft/output budget")
            channel = self._binding.StreamChannel.create()
            request.stream_channels = [channel]
            done = threading.Event()
            def watch_cancel():
                while not done.wait(.01):
                    if cancel_event.is_set():
                        channel.cancel()
                        return
            watcher = None
            if cancel_event is not None:
                if cancel_event.is_set():
                    raise RuntimeError("Verification cancelled")
                watcher = threading.Thread(target=watch_cancel, name="qwen-verify-cancel")
                watcher.start()
            try:
                result = self._runtime.verify_draft(request, list(candidate.ids), accept_top_k)
            finally:
                done.set()
                if watcher is not None:
                    watcher.join()
            cancelled = result.cancelled or (cancel_event is not None and cancel_event.is_set())
            if (commit and not cancelled and session is not None and result.output_ids
                    and result.output_ids[-1] == result.eos_id):
                session._turns = turns + [(text, result.output_text)]
                session._version += 1
            next_candidate = None
            if not cancelled and result.output_ids:
                ids = tuple(result.output_ids[:MAX_DRAFT_TOKENS])
                next_candidate = CandidateDraft(self, session, session._version if session else 0,
                    ids, "")  # IDs are authoritative; do not decode/re-encode a partial UTF-8 prefix.
            return VerifiedDraft(result, next_candidate)

    def prepare_candidate(self, text, candidate=None, *, history=None, max_draft_tokens=MAX_DRAFT_TOKENS,
                          accept_top_k=3, cancel_event=None):
        """Turn-complete edge: compute bounded total response IDs then pause, no text/history."""
        self._validate(text,1.,1.,1,max_draft_tokens)
        _validate_draft_limit(max_draft_tokens)
        if type(accept_top_k) is not int or accept_top_k not in (3,5):
            raise ValueError("accept_top_k must be 3 or 5")
        if isinstance(candidate,PreparedCandidate):
            candidate=candidate.candidate
        with self._lock:
            request,session,turns=self._prepare(text,history,max_draft_tokens,
                temperature=1.,top_p=1.,top_k=1)
            if candidate is not None and (not isinstance(candidate,CandidateDraft) or candidate.owner is not self
                    or candidate.session is not session or (session and candidate.version!=session._version)):
                raise ValueError("candidate belongs to changed/foreign session")
            if candidate is not None and not 1 <= len(candidate.ids) <= MAX_DRAFT_TOKENS:
                raise ValueError("candidate exceeds configured draft limit or is empty")
            ids=list(candidate.ids[:max_draft_tokens]) if candidate else []
            channel=self._binding.StreamChannel.create();request.stream_channels=[channel]
            done=threading.Event()
            def watch():
                while not done.wait(.01):
                    if cancel_event.is_set():channel.cancel();return
            watcher=None
            if cancel_event is not None:
                if cancel_event.is_set():raise RuntimeError("Preparation cancelled")
                watcher=threading.Thread(target=watch,name="qwen-prepare-cancel");watcher.start()
            try:
                state=self._runtime.prepare_candidate(request,ids,accept_top_k)
            finally:
                done.set()
                if watcher:watcher.join()
            if state.cancelled or (cancel_event is not None and cancel_event.is_set()):
                self._runtime.discard_prepared()
                raise RuntimeError("Preparation cancelled")
            draft=CandidateDraft(self,session,session._version if session else 0,tuple(state.output_ids),"")
            return PreparedCandidate(self,session,draft.version,text,tuple(turns),state,draft)

    def prepared_matches(self, prepared, text, *, history=None):
        """CPU-only exact-input/session/version/lease check; never schedules model work."""
        with self._lock:
            session=self._session(history)
            return (isinstance(prepared,PreparedCandidate) and prepared.owner is self
                and prepared.session is session and prepared.text==text
                and (session is None or session._version==prepared.version)
                and self._runtime is not None and prepared.state.lease==self._runtime.active_lease())

    def discard_prepared(self, prepared):
        with self._lock:
            if not isinstance(prepared,PreparedCandidate) or prepared.owner is not self:
                raise ValueError("foreign prepared state")
            if self._runtime is not None and prepared.state.lease==self._runtime.active_lease():
                self._runtime.discard_prepared()

    def resume_prepared(self, prepared, *, max_new_tokens=_DEFAULT_RESPONSE_BUDGET, cancel_event=None, commit=True):
        """Final Turn+VAD release. Same active lease only; no prefill or verification."""
        handle=VerificationStream()
        handle._iterator=self._resume_prepared(handle,prepared,max_new_tokens,cancel_event,commit)
        return handle

    def _resume_prepared(self,handle,prepared,max_new_tokens,cancel_event,commit,sampling=None):
        expected = PredGenPrepared if sampling is not None else PreparedCandidate
        if not isinstance(prepared, expected) or prepared.owner is not self:
            raise ValueError("foreign prepared state")
        if sampling is None:
            self._validate(prepared.text, 1., 1., 1, max_new_tokens)
        with self._lock:
            if (self._runtime is None or prepared.state.lease!=self._runtime.active_lease()
                    or (prepared.session and prepared.session._version!=prepared.version)):
                raise ValueError("prepared KV lease/session is stale; explicitly prepare again")
            if max_new_tokens<len(prepared.candidate.ids):raise ValueError("budget smaller than prepared response")
            channel=self._binding.StreamChannel.create()
            if cancel_event is not None and cancel_event.is_set():raise RuntimeError("Resume cancelled")
            results=[];errors=[];done=threading.Event();delivered=False;eos=False
            def run():
                try:results.append(self._runtime.resume_prepared(
                    prepared.state, max_new_tokens, channel, *(sampling or (1., 1., 1))))
                except BaseException as exc:errors.append(exc)
                finally:done.set()
            worker=threading.Thread(target=run,name="qwen-resume");worker.start()
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():channel.cancel();break
                    chunk=channel.wait_pop(25)
                    if chunk is not None:
                        yield chunk
                        if chunk.finished:
                            delivered=True;eos=chunk.reason==self._binding.FinishReason.END_ID;break
                    elif done.is_set():
                        if errors:raise errors[0]
                        raise RuntimeError("Resume ended without terminal chunk")
            finally:
                if not delivered:channel.cancel()
                worker.join()
                if results:
                    result=results[0]
                    successful=delivered and not result.cancelled and not errors and not (
                        cancel_event is not None and cancel_event.is_set())
                    session=prepared.session
                    if successful and eos and commit and session is not None:
                        session._turns=list(prepared.turns)+[(prepared.text,result.output_text)];session._version+=1
                    candidate=None
                    if successful and sampling is None:candidate=CandidateDraft(self,session,session._version if session else 0,
                        tuple(result.output_ids[:MAX_DRAFT_TOKENS]),"")
                    handle.result = result if sampling is not None else VerifiedDraft(result,candidate)
            if errors:raise errors[0]

    def stream_verify_draft(self, text, candidate, *, accept_top_k=3, max_new_tokens=_DEFAULT_RESPONSE_BUDGET,
                            history=None, cancel_event=None, commit=True):
        """Stream accepted prefix first, then genuine native AR deltas.

        Use as a context manager or close() on early exit. Only fully consumed
        delivered EOS commits. The per-call iterator exposes .result after exhaustion.
        """
        handle = VerificationStream()
        handle._iterator = self._stream_verify(handle, text, candidate, accept_top_k,
            max_new_tokens, history, cancel_event, commit)
        return handle

    def _stream_verify(self, handle, text, candidate, accept_top_k, max_new_tokens,
                       history, cancel_event, commit):
        self._validate(text, 1., 1., 1, max_new_tokens)
        if type(accept_top_k) is not int or accept_top_k not in (3, 5):
            raise ValueError("accept_top_k must be 3 or 5")
        if not isinstance(candidate, CandidateDraft) or candidate.owner is not self:
            raise ValueError("candidate must be a draft created by this model")
        with self._lock:
            request, session, turns = self._prepare(text, history, max_new_tokens,
                temperature=1., top_p=1., top_k=1)
            if session is not candidate.session or (session is not None and session._version != candidate.version):
                raise ValueError("candidate belongs to another or changed session")
            if not 1 <= len(candidate.ids) <= min(MAX_DRAFT_TOKENS, max_new_tokens):
                raise ValueError("candidate exceeds draft/output budget")
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Verification cancelled")
            channel = self._binding.StreamChannel.create()
            request.stream_channels = [channel]
            results, errors = [], []
            done = threading.Event()
            delivered_eos = False
            delivered_terminal = False
            def run():
                try:
                    results.append(self._runtime.verify_draft(request,list(candidate.ids),accept_top_k,[],False,True))
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    done.set()
            worker = threading.Thread(target=run,name="qwen-verify-stream")
            worker.start()
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        channel.cancel()
                        break
                    chunk = channel.wait_pop(25)
                    if chunk is not None:
                        yield chunk
                        if chunk.finished:
                            delivered_terminal = True
                            delivered_eos = chunk.reason == self._binding.FinishReason.END_ID
                            break
                    elif done.is_set():
                        if errors:
                            raise errors[0]
                        raise RuntimeError("Native verification ended without terminal chunk")
            finally:
                if not delivered_terminal:
                    channel.cancel()  # Wakes a producer blocked on the bounded queue.
                worker.join()
                if results:
                    result = results[0]
                    adopted = delivered_eos and not errors and not result.cancelled and not (
                        cancel_event is not None and cancel_event.is_set())
                    if commit and adopted and session is not None:
                        session._turns = turns + [(text,result.output_text)]
                        session._version += 1
                    next_candidate = None
                    if (delivered_terminal and not errors and not result.cancelled and
                            not (cancel_event is not None and cancel_event.is_set())):
                        next_candidate = CandidateDraft(self,session,session._version if session else 0,
                            tuple(result.output_ids[:MAX_DRAFT_TOKENS]),"")
                    handle.result = VerifiedDraft(result,next_candidate)
            if errors:
                raise errors[0]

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
