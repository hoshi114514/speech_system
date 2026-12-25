"""System-side frontend scheduling; no component changes.

VAD end reads existing ASR/TurnSense results without additional inference.
ASR revisions do not schedule/cancel preparation; final text equality is not required.
finish() is reserved for actual source EOS, and EOF never authorizes a reply.
The native ASR may endpoint before Silero; segment hypotheses are accumulated.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
import threading


class PCMFrames:
    def __init__(self):
        self.carry = b''

    def feed(self, pcm):
        import numpy as np
        if not isinstance(pcm, bytes) or len(pcm) % 2:
            raise ValueError('Expected whole PCM16LE samples')
        self.carry += pcm
        while len(self.carry) >= 1024:
            raw, self.carry = self.carry[:1024], self.carry[1024:]
            yield raw, np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0


def native_frontend(models=None, binding_dir=None, threads=1):
    root = Path(__file__).resolve().parent.parent
    models = Path(models or os.environ.get('FRONTEND_MODEL_DIR', root / 'models/frontend')).expanduser().resolve()
    directory = Path(binding_dir or os.environ.get('FRONTEND_BINDING_DIR', root / 'fromtend/build')).expanduser().resolve()
    path = directory / ('_frontend' + sysconfig.get_config_var('EXT_SUFFIX'))
    if not path.is_file():
        raise ImportError(f'Frontend binding for this Python ABI missing: {path}. '
                          'Request a matching binding from the frontend component owner; no automatic rebuild.')
    module = sys.modules.get('_frontend')
    if module is not None and Path(module.__file__).resolve() != path:
        raise ImportError('A frontend binding from another directory is already loaded')
    if module is None:
        spec = importlib.util.spec_from_file_location('_frontend', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules['_frontend'] = module
    return (module.Silero(str(models / 'silero_vad.onnx'), threads),
            module.TurnSense(str(models / 'turnsense_int8.onnx'), str(models / 'am.mvn'), threads))


class Drafts:
    """Official bounded candidate chain, one session and one serialized owner.

    Prepare requests coalesce in a single slot. Revisions revoke eligibility but
    keep reusable IDs; only semantic rising edges request intermediate inference.
    """
    def __init__(self, model, max_new_tokens=64, on_event=lambda event: None):
        self.model = model
        self.on_event = on_event
        self.session = model.new_session()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frontend-qwen')
        self.lock = threading.Lock()
        self.pending = self.worker = self.candidate = self.prepared = self.turn = None
        self.eligible = False
        self.stop = threading.Event()
        self.error = None

    def cancel(self):
        with self.lock:
            self.stop.set()
            self.pending = None
            self.eligible = False

    def new_turn(self, uid):
        self.cancel()
        with self.lock:
            self.turn = uid
            self.candidate = self.prepared = None
            self.error = None

    def prepare(self, key, text):
        with self.lock:
            self.stop.set()
            self.pending = key, text
            self.eligible = True
            if self.worker is None or self.worker.done():
                self.worker = self.pool.submit(self._drain)

    def _drain(self):
        while True:
            with self.lock:
                request, self.pending = self.pending, None
                if request is None:
                    # Clear while holding lock: a concurrent prepare must submit
                    # a successor instead of stranding the last coalesced slot.
                    self.worker = None
                    return
                key, text = request
                uid, candidate = self.turn, self.candidate
                stop = self.stop = threading.Event()
            try:
                self.on_event({'event': 'prepare_started', 'utterance': uid,
                               'version': key[1], 'text': text, 'has_candidate': candidate is not None})
                updated = self.model.prepare_candidate(text, candidate, history=self.session,
                    max_draft_tokens=8, accept_top_k=3, cancel_event=stop)
                self.on_event({'event': 'prepare_finished', 'utterance': uid,
                               'version': key[1], 'text': text})
                with self.lock:
                    if uid == self.turn:
                        self.candidate = updated.candidate
                        self.prepared = updated
            except Exception as exc:
                self.on_event({'event': 'prepare_failed', 'utterance': uid,
                               'version': key[1], 'cancelled': stop.is_set(), 'error': str(exc)})
                with self.lock:
                    if uid == self.turn and not stop.is_set():
                        self.error = exc

    def require_candidate(self, key):
        """CPU-only barrier check; a mismatch never triggers model inference."""
        with self.lock:
            prepared = self.prepared
            valid = self.eligible and self.turn == key[0] and self.error is None
        return bool(valid and prepared is not None and
                    self.model.prepared_matches(prepared, prepared.text, history=self.session))

    def final_stream(self, key, stop):
        """Resume a matching live lease; no final prefill/verification permitted."""
        if not self.require_candidate(key):
            raise RuntimeError('Prepared state no longer matches final text/session/lease')
        with self.lock:
            prepared = self.prepared
        stream = self.model.resume_prepared(prepared, commit=True,
                                            cancel_event=stop, max_new_tokens=64)
        terminal = False
        try:
            for chunk in stream:
                if stop.is_set():
                    return
                terminal = chunk.finished and chunk.reason.name == 'END_ID'
                yield chunk
            # Access only after exhaustion: this is when official history commits.
            result = stream.result
            if not terminal or result is None or result.cancelled or stop.is_set():
                raise RuntimeError('Final Qwen resume did not finish successfully')
            with self.lock:
                if self.turn == key[0]:
                    self.candidate = self.prepared = None
                    self.eligible = False
        finally:
            stream.close()

    async def close(self):
        self.cancel()
        await asyncio.to_thread(self.pool.shutdown, wait=True, cancel_futures=True)


class Gate:
    """Serialized audio owner. A release binds utterance + current ASR version."""
    def __init__(self, vad, turn, asr, drafts, *, silence_ms=300, interval_ms=100,
                 preroll_ms=200, asr_silence_ms=600, on_event=lambda event: None):
        if silence_ms < 0 or interval_ms <= 0 or preroll_ms < 0 or asr_silence_ms < 10:
            raise ValueError('Invalid frontend timing')
        self.vad, self.turn, self.asr, self.drafts = vad, turn, asr, drafts
        self.silence = round(silence_ms * 16)
        self.interval = round(interval_ms * 16)
        self.preroll = max(1024, round(preroll_ms * 32))
        self.asr_silence_ms = asr_silence_ms
        self.on_invalidate = lambda: None
        self.on_event = on_event
        self.position = self.next_turn = self.uid = self.version = 0
        self.active = self.ended = self.released = self.complete = False
        self.pause = None
        self.history = b''
        self.segments = {}
        self.text = ''
        self.semantic_key = None
        self.task_open = False
        self.task_samples = 0

    @property
    def key(self):
        return self.uid, self.version, self.text

    def invalidate(self, reset_semantic=True):
        self.drafts.cancel()
        self.semantic_key = None
        if reset_semantic:
            self.complete = False
        self.on_invalidate()

    async def accept_audio(self, pcm):
        if not self.task_open:
            return
        # Task cap is independent of native endpoint splits and VAD pauses.
        remaining = 28000 * 16 - self.task_samples
        pcm = pcm[:remaining * 2]
        if pcm:
            self.results(await asyncio.to_thread(self.asr.accept, pcm, task_id=self.uid))
            self.task_samples += len(pcm) // 2
        if self.task_samples == 28000 * 16:
            self.results(await asyncio.to_thread(self.asr.finish, task_id=self.uid))
            self.task_open = False
            self.on_event({'event': 'asr_task_limit', 'utterance': self.uid})

    def results(self, events):
        for event in events:
            if str(event.get('task_id', '')) != str(self.uid):
                self.on_event({'event': 'asr_stale_event', 'utterance': self.uid,
                               'task_id': event.get('task_id')})
                continue
            self.segments[event.get('segment', 0)] = (event['text'].strip(), event['is_final'])
        text = ' '.join(t for _, (t, _) in sorted(self.segments.items()) if t)
        if text != self.text:
            self.text = text
            self.version += 1
            # ASR participates in exact final matching ONLY, never preparation
            # decisions or cancellation of in-flight model work.
            self.semantic_key = None
            self.on_invalidate()
            self.on_event({'event': 'asr_revision', 'utterance': self.uid,
                           'version': self.version, 'text': self.text})

    async def classify(self):
        import numpy as np
        audio = np.frombuffer(self.history, dtype='<i2').astype(np.float32) / 32768.0
        probs = await asyncio.to_thread(self.turn.predict, audio)
        complete = int(np.argmax(probs)) == 0 and probs[0] >= .7
        self.on_event({'event': 'turn_result', 'utterance': self.uid, 'version': self.version,
                       'ended': self.ended, 'probabilities': list(map(float, probs))})
        rising = complete and not self.complete
        self.complete = complete
        if not complete:
            self.drafts.cancel()
            self.semantic_key = None
        elif self.text:
            self.semantic_key = self.key
            if rising:
                self.on_event({'event': 'prepare', 'utterance': self.uid,
                               'version': self.version, 'text': self.text})
                self.drafts.prepare(self.key, self.text)

    async def feed(self, raw, frame):
        self.position += 512
        self.history = (self.history + raw)[-256000:]
        probability = await asyncio.to_thread(self.vad.process, frame)
        ending = False
        if probability >= .5:
            if not self.active or self.released:
                self.invalidate()
                # Reset before publishing a new uid or accepting its preroll.
                uid = self.uid + 1
                await asyncio.to_thread(self.asr.start_task, uid)
                self.uid = uid
                self.task_open = True
                self.task_samples = 0
                self.drafts.new_turn(self.uid)
                self.version = 0
                self.segments = {}
                self.text = ''
                self.active, self.released, self.ended = True, False, False
                self.history = self.history[-self.preroll:]
                await self.accept_audio(self.history)
                raw = b''
                self.next_turn = self.position
            elif self.ended or self.pause is not None:
                self.invalidate()
                self.ended = False
                self.next_turn = self.position
            self.pause = None
        elif self.active and not self.ended and not self.released and probability < .35:
            if self.pause is None:
                self.pause = self.position
            if self.position - self.pause >= self.silence:
                self.ended = ending = True
        if not self.active or self.released:
            return None
        if not self.ended:
            if raw:
                await self.accept_audio(raw)
            if self.position >= self.next_turn:
                await self.classify()
                self.next_turn = self.position + self.interval
            return None
        if not ending:
            return None
        self.on_event({'event': 'vad_end', 'utterance': self.uid,
                       'audio_s': self.position / 16000, 'text': self.text,
                       'turn_complete': self.complete})
        # VAD-end only reads existing hypotheses/semantic state. No new ASR,
        # synthetic silence, finalization or semantic inference is permitted.
        if self.text and self.complete:
            self.semantic_key = self.key
            self.released = True
            # Keep its task until next start_task: release_skip can revoke this
            # authorization and resume the same conversational task.
            self.on_event({'event': 'release', 'utterance': self.uid, 'version': self.version, 'text': self.text})
            return self.key
        return None


async def run_frontend(source, gate, respond):
    """Audio consumption is independent of Qwen/TTS. Latest authorized turn wins."""
    frames = PCMFrames()
    response = None
    tasks = set()
    def invalidate():
        if response is not None and not response.done() and not response.cancelling():
            response.cancel()
    gate.on_invalidate = invalidate
    async def reply(key, previous):
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        if gate.released and gate.key == key and gate.semantic_key == key:
            matches = await asyncio.get_running_loop().run_in_executor(
                gate.drafts.pool, gate.drafts.require_candidate, key)
            if not matches:
                gate.on_event({'event': 'release_skip', 'reason': 'prepared_text_session_or_lease_mismatch',
                               'utterance': key[0], 'version': key[1], 'text': key[2]})
                if gate.key == key:
                    gate.released = False
                return
            if gate.released and gate.key == key and gate.semantic_key == key:
                await respond(key)
    try:
        async for pcm in source:
            for raw, frame in frames.feed(pcm):
                # Retrieve failures without accumulating finished reply tasks.
                for task in tuple(tasks):
                    if task.done():
                        tasks.remove(task)
                        if not task.cancelled():
                            task.result()
                key = await gate.feed(raw, frame)
                if key is not None:
                    response = asyncio.create_task(reply(key, response))
                    tasks.add(response)
        # Real EOS flushes ASR only; no fabricated VAD end / classification.
        if frames.carry and gate.active and not gate.ended and not gate.released:
            await gate.accept_audio(frames.carry)
        if gate.task_open:
            events = await asyncio.to_thread(gate.asr.finish, task_id=gate.uid)
            gate.task_open = False
            if gate.active and not gate.released:
                gate.results(events)
        if response is not None:
            result = (await asyncio.gather(response, return_exceptions=True))[0]
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                raise result
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if gate.task_open:
            await asyncio.to_thread(gate.asr.reset, task_id=gate.uid)
            gate.task_open = False
        await gate.drafts.close()
