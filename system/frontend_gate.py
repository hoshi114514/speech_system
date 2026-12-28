"""VAD-first frontend dispatcher with event-triggered ASR snapshots.

Silero consumes every 512-sample frame. Only active speech frames are queued to
SenseVoice; idle microphone silence is discarded after VAD classification.
"""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
import threading
import time
import time
from types import SimpleNamespace


class PCMFrames:
    def __init__(self):
        self.carry = b''

    def feed(self, pcm):
        import numpy as np
        if not isinstance(pcm, bytes) or len(pcm) % 2:
            raise ValueError('Expected PCM16LE')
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
        raise ImportError(f'Frontend binding missing: {path}')
    module = sys.modules.get('_frontend')
    if module is not None and Path(module.__file__).resolve() != path:
        raise ImportError('A different frontend binding is already loaded')
    if module is None:
        spec = importlib.util.spec_from_file_location('_frontend', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules['_frontend'] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop('_frontend', None)
            raise
    return (module.Silero(str(models / 'silero_vad.onnx'), threads),
            module.TurnSense(str(models / 'turnsense_int8.onnx'), str(models / 'am.mvn'), threads))


class Drafts:
    def __init__(self, model, on_event=lambda event: None, prepare_tokens=15):
        self.model = model
        self.prepare_tokens = prepare_tokens
        self.on_event = on_event
        self.session = model.new_session()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frontend-qwen')
        self.lock = threading.Lock()
        self.pending = self.worker = self.prepared = self.candidate = self.turn = None
        self.stop = threading.Event()
        self.error = None
        self.eligible = False

    def _event(self, event, started=None, **extra):
        now = time.time()
        payload = dict(event, system_time=now,
                       system_time_iso=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(now)),
                       system_time_ms=int(now * 1000), **extra)
        if started is not None:
            payload['duration_ms'] = round((time.perf_counter() - started) * 1000, 3)
        self.on_event(payload)

    def cancel(self):
        with self.lock:
            self.stop.set()
            self.pending = None
            self.eligible = False

    def new_turn(self, uid):
        self.cancel()
        with self.lock:
            self.turn = uid
            self.prepared = self.candidate = None
            self.error = None

    def prepare(self, key, text):
        with self.lock:
            self.pending = (key, text)
            self.eligible = True
            if self.worker is None or self.worker.done():
                self.worker = self.pool.submit(self._drain)

    def _drain(self):
        while True:
            with self.lock:
                request, self.pending = self.pending, None
                if request is None:
                    self.worker = None
                    return
                key, text = request
                uid, candidate = self.turn, self.candidate
                stop = self.stop = threading.Event()
            try:
                started = time.perf_counter()
                self._event({'event': 'prepare_started', 'utterance': uid,
                             'version': key[1], 'text': text,
                             'has_candidate': candidate is not None})
                prepared = self.model.prepare(
                    text, history=self.session, max_draft_tokens=self.prepare_tokens,
                    temperature=0.7, top_p=0.9, top_k=50, cancel_event=stop)
                self._event({'event': 'prepare_finished', 'utterance': uid,
                             'version': key[1], 'text': text}, started=started)
                with self.lock:
                    if uid == self.turn:
                        self.prepared, self.candidate = prepared, prepared.candidate
            except Exception as exc:
                self._event({'event': 'prepare_failed', 'utterance': uid,
                             'version': key[1], 'cancelled': stop.is_set(),
                             'error': str(exc)}, started=started)
                with self.lock:
                    if uid == self.turn and not stop.is_set():
                        self.error = exc

    def require_candidate(self, key):
        with self.lock:
            prepared = self.prepared
            valid = self.eligible and self.turn == key[0] and self.error is None
        return bool(valid and prepared is not None)

    def prefix(self, key, count):
        started = time.perf_counter()
        with self.lock:
            prepared = self.prepared
        if not self.require_candidate(key):
            raise RuntimeError('Prepared candidate missing/stale')
        result = self.model.output_token(prepared, count)
        self._event({'event': 'output_token_finished', 'utterance': key[0],
                     'version': key[1], 'count': count,
                     'emitted_tokens': result.emitted_tokens,
                     'remaining_tokens': result.remaining_tokens}, started=started)
        return result

    def resume(self, key, stop):
        if not self.require_candidate(key):
            raise RuntimeError('Prepared candidate missing/stale')
        with self.lock:
            prepared = self.prepared
        stream = self.model.finalize(prepared, commit=True, cancel_event=stop,
                                     max_new_tokens=256)
        finalize_started = time.perf_counter()
        self._event({'event': 'finalize_started', 'utterance': key[0], 'version': key[1]})
        terminal = False
        try:
            for chunk in stream:
                if stop.is_set():
                    return
                terminal = chunk.finished and chunk.reason.name == 'END_ID'
                yield chunk
            result = stream.result
            self._event({'event': 'finalize_finished', 'utterance': key[0],
                         'version': key[1]}, started=finalize_started)
            if not terminal or result is None or result.cancelled or stop.is_set():
                raise RuntimeError('Qwen resume incomplete')
            with self.lock:
                if self.turn == key[0]:
                    self.prepared = self.candidate = None
                    self.eligible = False
        finally:
            stream.close()

    async def close(self):
        self.cancel()
        await asyncio.to_thread(self.pool.shutdown, wait=True, cancel_futures=True)


class Gate:
    """Decision state; VAD runs in a separate loop and drops idle audio."""
    def __init__(self, vad, turn, asr, drafts, *, silence_ms=300,
                 fallback_ms=200, interval_ms=100, preroll_ms=200,
                 on_event=lambda event: None):
        if silence_ms < 0 or fallback_ms < 0 or interval_ms <= 0:
            raise ValueError('Invalid frontend timing')
        self.vad, self.turn, self.asr, self.drafts = vad, turn, asr, drafts
        self.silence = round(silence_ms * 16)
        self.fallback = round(fallback_ms * 16)
        self.interval = round(interval_ms * 16)
        self.preroll = max(1024, round(preroll_ms * 32))
        self.on_event = on_event
        self.position = self.next_turn = self.uid = self.version = 0
        self.vad_frame_count = 0
        self.vad_processing_ms = 0.0
        self.speech_end_wall = None
        self.active = self.ended = self.released = self.complete = False
        self.task_open = False
        self.task_samples = self.snapshot_samples = 0
        self.pause = None
        self.history = b''
        self.segments = {}
        self.text = ''
        self.prepared_text = None
        self.semantic_key = None
        self.fallback_done = False

    @property
    def key(self):
        return self.uid, self.version, self.text

    async def accept_task(self, pcm):
        if not self.task_open or not pcm:
            return
        remaining = 28000 * 16 - self.task_samples
        pcm = pcm[:remaining * 2]
        if pcm:
            events = await asyncio.to_thread(self.asr.accept, pcm, task_id=self.uid)
            self.task_samples += len(pcm) // 2
            self.results(events, 'accept')
        if self.task_samples >= 28000 * 16:
            events = await asyncio.to_thread(self.asr.finish, task_id=self.uid)
            self.task_open = False
            self.results(events, 'task_limit')
            self.on_event({'event': 'asr_task_limit', 'utterance': self.uid})

    def results(self, events, source):
        changed = False
        for event in events or ():
            if str(event.get('task_id', '')) != str(self.uid):
                self.on_event({'event': 'asr_stale_event', 'utterance': self.uid,
                               'task_id': event.get('task_id')})
                continue
            text = event.get('text', '').strip()
            if text != self.text:
                self.text = text
                self.version += 1
                changed = True
                self.on_event({'event': 'asr_revision', 'utterance': self.uid,
                               'version': self.version, 'source': source, 'text': text})
        return changed

    async def snapshot(self, source):
        if not self.task_open or self.task_samples <= self.snapshot_samples:
            return False
        events = await asyncio.to_thread(self.asr.recognize_snapshot, self.uid)
        changed = self.results(events, source)
        self.snapshot_samples = self.task_samples
        self.on_event({'event': 'asr_snapshot', 'utterance': self.uid,
                       'source': source, 'sample_end': self.task_samples,
                       'text_changed': changed, 'text': self.text})
        if self.complete and self.text and self.prepared_text != self.text:
            self.semantic_key = self.key
            self.drafts.prepare(self.key, self.text)
            self.prepared_text = self.text
        return changed

    async def classify(self):
        import numpy as np
        audio = np.frombuffer(self.history, dtype='<i2').astype(np.float32) / 32768.0
        probs = await asyncio.to_thread(self.turn.predict, audio)
        complete = int(np.argmax(probs)) == 0 and probs[0] >= .7
        rising = complete and not self.complete
        self.complete = complete
        self.on_event({'event': 'turn_result', 'utterance': self.uid,
                       'version': self.version, 'ended': self.ended,
                       'probabilities': list(map(float, probs))})
        if not complete:
            self.semantic_key = None
        elif rising:
            await self.snapshot('turn_complete')

    async def handle(self, event):
        kind = event['kind']
        self.position = event['position']
        if kind == 'start':
            uid = self.uid + 1
            await asyncio.to_thread(self.asr.start_task, uid)
            self.uid = uid
            self.task_open = True
            self.task_samples = self.snapshot_samples = 0
            self.drafts.new_turn(uid)
            self.version = 0
            self.text = ''
            self.segments = {}
            self.prepared_text = None
            self.active = True
            self.ended = self.released = self.complete = False
            self.pause = None
            self.history = event['raw'][-self.preroll:]
            await self.accept_task(self.history)
            self.next_turn = self.position
            return None
        if kind in ('audio', 'silence', 'resume'):
            if kind == 'resume':
                self.ended = False
                self.fallback_done = False
                self.pause = None
                self.next_turn = self.position
            if self.active and not self.released:
                raw = event['raw']
                self.history = (self.history + raw)[-256000:]
                # Idle/trailing silence is consumed by VAD/TurnSense only;
                # never append it to SenseVoice's task buffer.
                if kind != 'silence':
                    await self.accept_task(raw)
            if self.active and not self.ended and not self.released and self.position >= self.next_turn:
                await self.classify()
            return None
        if kind == 'fallback':
            self.fallback_done = True
            await self.snapshot('silence_200ms')
            return None
        if kind == 'end':
            self.ended = True
            self.speech_end_wall = time.time() - self.silence / 16000
            self.on_event({'event': 'vad_end', 'utterance': self.uid,
                           'audio_s': self.position / 16000, 'turn_complete': self.complete,
                           'speech_end_wall_time': self.speech_end_wall,
                           'speech_end_iso': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(self.speech_end_wall)),
                           'text': self.text})
            if self.text and self.complete and self.prepared_text:
                self.semantic_key = self.key
                self.released = True
                self.on_event({'event': 'release', 'utterance': self.uid,
                               'version': self.version, 'text': self.text})
                return self.key
            return None
        if kind == 'eos':
            if self.task_open:
                events = await asyncio.to_thread(self.asr.finish, task_id=self.uid)
                self.task_open = False
                self.results(events, 'eos')
            return None
        raise ValueError(f'Unknown VAD event {kind}')


async def run_frontend(source, gate, respond):
    """Keep VAD consuming all frames; only active audio enters Gate/ASR."""
    frames = PCMFrames()
    events = asyncio.Queue(maxsize=256)
    responses = set()
    response = None
    error = None
    preroll = deque(maxlen=max(1, gate.preroll // 1024))
    vad_active = vad_ended = False
    pause_start = None
    fallback_sent = False
    position = 0

    async def enqueue(event, speech=False):
        if events.full() and speech:
            raise RuntimeError('Speech decision queue fell behind; refusing to drop active audio')
        await events.put(event)

    async def vad_loop():
        nonlocal vad_active, vad_ended, pause_start, fallback_sent, position
        async for pcm in source:
            for raw, frame in frames.feed(pcm):
                position += 512
                preroll.append(raw)
                frame_started = time.perf_counter()
                probability = await asyncio.to_thread(gate.vad.process, frame)
                gate.vad_frame_count += 1
                gate.vad_processing_ms += (time.perf_counter() - frame_started) * 1000
                if probability >= .5:
                    if not vad_active or gate.released:
                        vad_active = True
                        vad_ended = False
                        pause_start = None
                        fallback_sent = False
                        await enqueue({'kind': 'start', 'raw': b''.join(preroll), 'position': position}, True)
                    elif vad_ended:
                        vad_ended = False
                        pause_start = None
                        fallback_sent = False
                        await enqueue({'kind': 'resume', 'raw': raw, 'position': position}, True)
                    else:
                        await enqueue({'kind': 'audio', 'raw': raw, 'position': position}, True)
                elif vad_active and not vad_ended:
                    if pause_start is None:
                        pause_start = position
                    elapsed = position - pause_start
                    if elapsed >= gate.silence:
                        vad_ended = True
                        await enqueue({'kind': 'end', 'position': position})
                    else:
                        # VAD-only silence is never sent to the ASR decision queue.
                        if not fallback_sent and elapsed >= gate.fallback:
                            fallback_sent = True
                            await enqueue({'kind': 'fallback', 'position': position})
        await enqueue({'kind': 'eos', 'position': position})

    async def decision_loop():
        nonlocal response, error
        while True:
            event = await events.get()
            key = await gate.handle(event)
            if key is not None:
                async def reply(k=key, previous=response):
                    if previous is not None:
                        await asyncio.gather(previous, return_exceptions=True)
                    if gate.released and gate.key == k:
                        matches = await asyncio.get_running_loop().run_in_executor(
                            gate.drafts.pool, gate.drafts.require_candidate, k)
                        if not matches:
                            gate.released = False
                            gate.on_event({'event': 'release_skip', 'reason': 'candidate_unready_or_stale',
                                           'utterance': k[0]})
                            return
                        await respond(k, speech_end_wall_time=gate.speech_end_wall,
                                      frontend_timing={'vad_frames': gate.vad_frame_count,
                                                       'vad_processing_ms': round(gate.vad_processing_ms, 3),
                                                       'vad_avg_frame_ms': round(gate.vad_processing_ms / gate.vad_frame_count, 3)
                                                       if gate.vad_frame_count else None})
                response = asyncio.create_task(reply())
                responses.add(response)
            if event['kind'] == 'eos':
                break

    try:
        vad_task = asyncio.create_task(vad_loop())
        decision_task = asyncio.create_task(decision_loop())
        done, pending = await asyncio.wait((vad_task, decision_task), return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            if not task.cancelled() and task.exception():
                raise task.exception()
        await asyncio.gather(vad_task, decision_task)
        if responses:
            await asyncio.gather(*responses)
    finally:
        for task in (locals().get('vad_task'), locals().get('decision_task')):
            if task is not None and not task.done(): task.cancel()
        await asyncio.gather(*(task for task in (locals().get('vad_task'), locals().get('decision_task')) if task is not None), return_exceptions=True)
        await asyncio.gather(*responses, return_exceptions=True)
        await gate.drafts.close()
