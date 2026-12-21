"""Python control plane; native C++ performs all model/feature computation.

feed() takes exactly 512 new mono float32 samples at 16 kHz. Use one
StreamingFrontend per stream, serially. Events are requests, not real LLM/TTS.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from _frontend import Silero, TurnSense


class StreamingFrontend:
    def __init__(self, models, silence_ms=300, turn_interval_ms=100,
                 complete_threshold=0.7, threads=1):
        if silence_ms < 0 or turn_interval_ms <= 0 or not 0 <= complete_threshold <= 1:
            raise ValueError('Invalid timing/threshold')
        models = Path(models)
        self.vad = Silero(str(models/'silero_vad.onnx'), threads)
        self.turn = TurnSense(str(models/'turnsense_int8.onnx'), str(models/'am.mvn'), threads)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.position = self.last_voice = self.next_turn = 0
        self.silence_samples = round(silence_ms*16)
        self.interval = round(turn_interval_ms*16)
        self.threshold = complete_threshold
        self.active = self.ended = self.released = False
        self.pause_start = None
        self.history = np.empty(0, np.float32)
        self.latest = self.draft = None
        self.sequence = self.utterance = 0
        self.closed = False
        self.turn_complete = False

    def _cancel(self, events, reason):
        if self.draft is not None:
            events.append(dict(event='draft_cancel', draft_id=self.draft, reason=reason))
            self.draft = None

    def _collect(self, events):
        if self.future is None or not self.future.done():
            return
        uid, cutoff, probs = self.future.result()
        self.future = None
        if uid != self.utterance or self.released or not self.active:
            return
        self.latest = (cutoff, probs)
        complete = int(np.argmax(probs)) == 0 and probs[0] >= self.threshold
        events.append(dict(event='turn_result', snapshot_end_s=cutoff/16000,
                           probabilities=dict(zip(('complete','incomplete','invalid'), probs))))
        rising = complete and not self.turn_complete
        self.turn_complete = complete
        if not complete:
            self._cancel(events, 'semantic_incomplete')
        elif rising:
            self.sequence += 1
            self.draft = self.sequence
            events.append(dict(event='prepare', draft_id=self.draft))

    def feed(self, chunk):
        if self.closed:
            raise RuntimeError('Frontend is closed')
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.shape != (512,) or not np.isfinite(chunk).all():
            raise ValueError('Expected 512 finite mono samples at 16 kHz')
        events = []
        self.position += 512
        prob = self.vad.process(chunk)
        self.history = np.concatenate((self.history, chunk))[-128000:]
        if prob >= 0.5:
            if not self.active or self.released:
                if self.released:
                    events.append(dict(event='interrupt', reason='speech_after_release'))
                    self.history = self.history[-2112:]
                self.utterance += 1
                self.active = True
                self.released = False
                self.latest = None
                self.turn_complete = False
                self._cancel(events, 'new_utterance')
                events.append(dict(event='vad_start'))
            elif self.ended:
                events.append(dict(event='vad_resume'))
            self.last_voice = self.position
            self.ended = False
            self.pause_start = None
        elif self.active and not self.ended and prob < 0.35:
            if self.pause_start is None:
                self.pause_start = self.position
            if self.position-self.pause_start >= self.silence_samples:
                self.ended = True
                events.append(dict(event='vad_end', boundary_s=(self.pause_start-512)/16000))
        self._collect(events)
        if self.active and self.ended and not self.released and self.latest is not None:
            cutoff, probs = self.latest
            if cutoff >= self.last_voice and int(np.argmax(probs)) == 0 and probs[0] >= self.threshold and self.draft is not None:
                self.released = True
                events.append(dict(event='release', draft_id=self.draft))
                self.draft = None
        if self.active and not self.released and self.future is None and self.position >= self.next_turn:
            uid, cutoff, snapshot = self.utterance, self.position, self.history.copy()
            def run():
                return uid, cutoff, self.turn.predict(snapshot)
            self.future = self.pool.submit(run)
            self.next_turn = self.position+self.interval
        for event in events:
            event.update(audio_s=self.position/16000, utterance=self.utterance)
        return events

    def invalidate_draft(self):
        """Call for ASR text revisions; returns cancellation events.

        Caller must additionally bind actual generation jobs to its ASR version
        and check that version before playback. This module has no ASR input.
        """
        events = []
        self._cancel(events, 'asr_revision')
        self.turn_complete = False
        self.latest = None
        # Prevent an in-flight old snapshot from re-authorizing the draft.
        self.utterance += 1
        return events

    def close(self):
        if not self.closed:
            self.closed = True
            self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
