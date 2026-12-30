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


def _cancel_watcher(cancel_event, done, channel):
    """Cancel a native stream only on request; exit when its owner finishes."""
    while not done.wait(0.01):
        if cancel_event.is_set():
            channel.cancel()
            return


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


@dataclass
class LLMState:
    """Mutable state-machine lease for one PredGen turn.

    All strict-flow operations update this object in place.  ``native`` owns
    the active KV lease; ``draft_ids`` are the latest raw candidate IDs and
    ``output_tokens_emitted`` is the downstream delivery cursor.
    """
    owner: object
    session: object
    version: int
    text: str
    turns: tuple
    native: object
    accepted_ids: tuple
    draft_ids: tuple
    candidate: CandidateDraft
    status: str = "prepared"
    resumable: bool = False
    draft_budget: int = MAX_DRAFT_TOKENS

    def __getattr__(self, name):
        """Forward native diagnostics without duplicating them in the Python state."""
        native = self.__dict__.get("native")
        if native is not None:
            return getattr(native, name)
        raise AttributeError(name)

    @property
    def state(self):
        """Compatibility view of the native state used by older callers."""
        return self.native

    @property
    def diagnostics(self):
        return self.native

    @property
    def lease(self):
        return self.native.lease

    @property
    def paused(self):
        return bool(self.native.paused)

    @property
    def cancelled(self):
        return bool(self.native.cancelled)

    @property
    def is_resumable(self):
        return bool(self.resumable or getattr(self.native, "resumable", False))

    @property
    def output_ids(self):
        return tuple(self.native.output_ids)

    @property
    def written_kv(self):
        return self.native.written_kv

    @property
    def rejected_index(self):
        return self.native.rejected_index

    @property
    def verified_positions(self):
        return self.native.verified_positions

    @property
    def output_tokens_emitted(self):
        return self.native.output_tokens_emitted

    @property
    def remaining_output_tokens(self):
        return max(0, len(self.draft_ids) - self.output_tokens_emitted)


# Compatibility names: strict verification and preparation now share one
# mutable state object rather than two unrelated immutable wrappers.
PredGenPrepared = LLMState
PredGenVerification = LLMState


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

    def _make_state(self, *, text, session, turns, native, accepted_ids, draft_ids,
                    state=None, status="prepared", resumable=False, draft_budget=None):
        """Create or mutate the one state-machine object for a PredGen turn."""
        accepted_ids = tuple(accepted_ids)
        draft_ids = tuple(draft_ids)
        target = state
        if target is None:
            candidate = CandidateDraft(self, session, session._version if session else 0, draft_ids, "")
            target = LLMState(self, session, session._version if session else 0, text, tuple(turns),
                              native, accepted_ids, draft_ids, candidate, status, resumable,
                              int(draft_budget if draft_budget is not None else (len(draft_ids) or MAX_DRAFT_TOKENS)))
        else:
            target.session = session
            target.version = session._version if session else target.version
            target.text = text
            target.turns = tuple(turns)
            target.native = native
            target.accepted_ids = accepted_ids
            target.draft_ids = draft_ids
            target.candidate = CandidateDraft(self, session, target.version, draft_ids, "")
            target.status = status
            target.resumable = bool(resumable)
            target.draft_budget = int(draft_budget if draft_budget is not None else target.draft_budget)
        return target

    def _state_from_candidate(self, candidate):
        if isinstance(candidate, LLMState):
            if candidate.owner is not self:
                raise ValueError("state must come from this model")
            return candidate, candidate.candidate
        if isinstance(candidate, CandidateDraft) and candidate.owner is self:
            return None, candidate
        raise ValueError("candidate/state must come from this model")

    def _state_lease_valid(self, state):
        return (self._runtime is not None and state.owner is self
                and state.native.lease == self._runtime.active_lease()
                and (state.session is None or state.session._version == state.version))

    # Strict experimental PredGen state-machine API.  The same mutable LLMState
    # is advanced by verify, prepare, output_token and finalize.
    def verify(self, text, state_or_candidate, *, accept_top_k=3, history=None, cancel_event=None):
        """Validate retained draft IDs only; update and return the same LLMState."""
        if type(accept_top_k) is not int or accept_top_k not in (3, 5):
            raise ValueError("accept_top_k must be 3 or 5")
        state, candidate = self._state_from_candidate(state_or_candidate)
        if not 1 <= len(candidate.ids) <= MAX_DRAFT_TOKENS:
            raise ValueError("candidate exceeds configured draft limit or is empty")
        with self._lock:
            request, session, turns = self._prepare(text, history, len(candidate.ids),
                temperature=1., top_p=1., top_k=1)
            expected_session = state.session if state is not None else candidate.session
            expected_version = state.version if state is not None else candidate.version
            if session is not expected_session or (session is not None and session._version != expected_version):
                raise ValueError("candidate belongs to another or changed session")
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Verification cancelled")
            native = self._runtime.verify_draft_only(request, list(candidate.ids), accept_top_k)
            accepted = tuple(native.accepted_ids)
            draft_ids = tuple(candidate.ids)
            if state is None:
                state = self._make_state(text=text, session=session, turns=turns, native=native,
                    accepted_ids=accepted, draft_ids=draft_ids, status="verified")
            else:
                state = self._make_state(text=text, session=session, turns=turns, native=native,
                    accepted_ids=accepted, draft_ids=draft_ids, state=state, status="verified")
            return state

    def prepare(self, text, verified=None, *, history=None, max_draft_tokens=MAX_DRAFT_TOKENS,
                temperature=0.7, top_p=0.9, top_k=50, cancel_event=None, state=None, resume=False):
        """Fill the draft on the current state; cancellation returns a resumable state."""
        _validate_draft_limit(max_draft_tokens)
        self._validate(text, temperature, top_p, top_k, max_draft_tokens)
        if state is not None and verified is not None:
            raise ValueError("pass either state or verified, not both")
        verified = state if state is not None else verified
        with self._lock:
            session = self._session(history)
            source_state = verified if isinstance(verified, LLMState) else None
            accepted = ()
            if cancel_event is not None and cancel_event.is_set():
                if source_state is not None and source_state.is_resumable:
                    return source_state
                raise RuntimeError("Preparation cancelled")
            if source_state is not None:
                if source_state.owner is not self or source_state.session is not session:
                    raise ValueError("state belongs to another model/session")
                accepted = tuple(source_state.accepted_ids)
                if source_state.native.verified_only:
                    # verify() already left prompt + accepted prefix KV active.
                    # Refill via resumePrepared so only the missing candidate is
                    # decoded; this avoids a second multi-position verification.
                    if source_state.text != text:
                        raise ValueError("verified state text does not match prepare text")
                    if source_state.native.lease != self._runtime.active_lease():
                        raise ValueError("verified state lease is stale")
                    channel = self._binding.StreamChannel.create()
                    done = threading.Event()
                    watcher = None
                    if cancel_event is not None:
                        watcher = threading.Thread(
                            target=_cancel_watcher,
                            args=(cancel_event, done, channel),
                            name="qwen-prepare-verified-cancel", daemon=True)
                        watcher.start()
                    try:
                        native = self._runtime.resume_prepared(
                            source_state.native, max_draft_tokens, channel,
                            temperature, top_p, top_k, False, True)
                    except BaseException:
                        self._runtime.invalidate_active_cache()
                        raise
                    finally:
                        done.set()
                        if watcher is not None:
                            watcher.join()
                    prepared_ids = tuple(native.output_ids) or accepted
                    source_state.native = native
                    source_state.accepted_ids = prepared_ids
                    source_state.draft_ids = prepared_ids
                    source_state.candidate = CandidateDraft(self, session, source_state.version, prepared_ids, "")
                    source_state.status = "partial" if native.cancelled else "prepared"
                    source_state.resumable = bool(native.resumable)
                    source_state.draft_budget = max_draft_tokens
                    return source_state
                if source_state.is_resumable:
                    # A canceled prepare already sampled these IDs under this
                    # input; resuming the same text should continue from its
                    # written KV rather than run verification again.
                    if source_state.text != text:
                        raise ValueError("new text requires verify(text, state) before prepare")
                    if source_state.native.lease != self._runtime.active_lease():
                        raise ValueError("partial prepared lease is stale")
                    channel = self._binding.StreamChannel.create()
                    done = threading.Event()
                    watcher = None
                    if cancel_event is not None:
                        watcher = threading.Thread(
                            target=_cancel_watcher,
                            args=(cancel_event, done, channel),
                            name="qwen-prepare-resume-cancel", daemon=True)
                        watcher.start()
                    try:
                        native = self._runtime.resume_prepared(
                            source_state.native, max_draft_tokens, channel,
                            temperature, top_p, top_k, False, True)
                    except BaseException:
                        self._runtime.invalidate_active_cache()
                        raise
                    finally:
                        done.set()
                        if watcher is not None:
                            watcher.join()
                    prepared_ids = tuple(native.output_ids) or tuple(source_state.draft_ids)
                    source_state.native = native
                    source_state.accepted_ids = prepared_ids
                    source_state.draft_ids = prepared_ids
                    source_state.candidate = CandidateDraft(self, session, source_state.version, prepared_ids, "")
                    source_state.status = "partial" if native.cancelled else "prepared"
                    source_state.resumable = bool(native.resumable)
                    source_state.draft_budget = max_draft_tokens
                    return source_state
            elif isinstance(verified, CandidateDraft):
                accepted = tuple(verified.ids)
            elif verified is not None:
                raise ValueError("verified must be an LLMState or candidate from this model")
            if len(accepted) > max_draft_tokens:
                raise ValueError("accepted IDs exceed preparation budget")
            # A verification-only state has already written the exact accepted
            # prefix KV. Refill from that lease using the accepted IDs, without
            # discarding/re-prefilling the whole prompt.
            request, session, turns = self._prepare(text, history, max_draft_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k)
            channel = None
            done = threading.Event()
            watcher = None
            if cancel_event is not None:
                channel = self._binding.StreamChannel.create()
                channel.set_stream_interval(1_000_000_000)
                request.stream_channels = [channel]
                watcher = threading.Thread(
                    target=_cancel_watcher,
                    args=(cancel_event, done, channel),
                    name="qwen-prepare-state-cancel", daemon=True)
                watcher.start()
            try:
                native = self._runtime.prepare_candidate(request, list(accepted), 3)
            except BaseException:
                # Native failures do not represent cooperative cancellation; only
                # those failures revoke the active-KV lease.
                self._runtime.invalidate_active_cache()
                raise
            finally:
                done.set()
                if watcher is not None:
                    watcher.join()
            prepared_ids = tuple(native.output_ids) or tuple(native.accepted_ids) or accepted
            resumable = bool(native.resumable or (native.cancelled and prepared_ids and native.written_kv))
            status = "partial" if native.cancelled else "prepared"
            return self._make_state(text=text, session=session, turns=turns, native=native,
                accepted_ids=prepared_ids, draft_ids=prepared_ids, state=source_state,
                status=status, resumable=resumable, draft_budget=max_draft_tokens)

    def output_token(self, prepared, count):
        """Consume a prepared slice and update the same state without inference."""
        if not isinstance(prepared, LLMState) or prepared.owner is not self:
            raise ValueError("state must come from this model")
        if type(count) is not int or not 1 <= count <= MAX_DRAFT_TOKENS:
            raise ValueError(f"count must be an integer in [1, {MAX_DRAFT_TOKENS}]")
        with self._lock:
            if not self._state_lease_valid(prepared):
                raise ValueError("prepared KV lease/session is stale; explicitly prepare again")
            native = self._runtime.output_prepared_tokens(prepared.native, count)
            prepared.status = "outputting"
            if native.remaining_tokens == 0:
                prepared.status = "prepared"
            return OutputTokenChunk(tuple(native.token_ids), native.text, native.emitted_tokens,
                                    native.remaining_tokens, native.reached_eos)

    def finalize(self, prepared, *, temperature=0.7, top_p=0.9, top_k=50,
                 max_new_tokens=_DEFAULT_RESPONSE_BUDGET, cancel_event=None, commit=True):
        """Continue the same state lease; update it again if cancellation occurs."""
        if not isinstance(prepared, LLMState) or prepared.owner is not self:
            raise ValueError("state must come from this model")
        self._validate(prepared.text, temperature, top_p, top_k, max_new_tokens)
        with self._lock:
            if not self._state_lease_valid(prepared):
                raise ValueError("prepared KV lease/session is stale; explicitly prepare again")
            if max_new_tokens < len(prepared.draft_ids):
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

    def _resume_prepared(self, handle, prepared, max_new_tokens, cancel_event, commit, sampling=None):
        if not isinstance(prepared, LLMState) or prepared.owner is not self:
            raise ValueError("state must come from this model")
        if sampling is None:
            self._validate(prepared.text, 1., 1., 1, max_new_tokens)
        with self._lock:
            if not self._state_lease_valid(prepared):
                raise ValueError("prepared KV lease/session is stale; explicitly prepare again")
            if max_new_tokens < len(prepared.draft_ids):
                raise ValueError("budget smaller than prepared response")
            channel = self._binding.StreamChannel.create()
            if cancel_event is not None and cancel_event.is_set():
                prepared.status = "partial"
                prepared.resumable = True
                raise RuntimeError("Resume cancelled before native work")
            results, errors = [], []
            done = threading.Event()
            delivered = False
            eos = False
            prepared.status = "finalizing"

            def run():
                try:
                    results.append(self._runtime.resume_prepared(
                        prepared.native, max_new_tokens, channel,
                        *(sampling or (1., 1., 1)), True, False))
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    done.set()

            worker = threading.Thread(target=run, name="qwen-resume")
            worker.start()
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        channel.cancel()
                    chunk = channel.wait_pop(25)
                    if chunk is not None:
                        yield chunk
                        if chunk.finished:
                            delivered = True
                            eos = chunk.reason == self._binding.FinishReason.END_ID
                            break
                    elif done.is_set():
                        if errors:
                            raise errors[0]
                        raise RuntimeError("Resume ended without terminal chunk")
            finally:
                if not delivered:
                    channel.cancel()
                worker.join()
                if results:
                    result = results[0]
                    successful = delivered and not result.cancelled and not errors and not (
                        cancel_event is not None and cancel_event.is_set())
                    prepared.native = result
                    prepared.draft_ids = tuple(result.output_ids[:MAX_DRAFT_TOKENS]) or prepared.draft_ids
                    prepared.candidate = CandidateDraft(self, prepared.session, prepared.version,
                                                        prepared.draft_ids, "")
                    prepared.status = "completed" if successful and eos else (
                        "partial" if result.resumable else "cancelled")
                    prepared.resumable = bool(result.resumable)
                    if successful and eos and commit and prepared.session is not None:
                        prepared.session._turns = list(prepared.turns) + [(prepared.text, result.output_text)]
                        prepared.session._version += 1
                    handle.result = result
            if errors:
                raise errors[0]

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
