#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Exercise native text-demand/first-acoustic-chunk coordination without WebSocket."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_config import check_config


class NativePair:
    def __init__(self, config: Path, work: Path):
        self.config = config
        self.work = work
        self.events: queue.Queue[tuple[str, dict]] = queue.Queue()
        self.backlog: list[tuple[str, dict]] = []
        self.procs: dict[str, subprocess.Popen] = {}
        self.readers: list[threading.Thread] = []
        self.write_locks = {name: threading.Lock() for name in ('llm', 'acoustic')}
        self.generation = 1
        self.llm_done = False

    def start(self):
        env = os.environ.copy()
        cuda_home = Path(env.get('CUDA_HOME', '/usr/local/cuda'))
        trt_lib = env.get('TRT_LIB_DIR', '/usr/lib/x86_64-linux-gnu')
        owned = [str(ROOT / 'build/lib'), trt_lib, str(cuda_home / 'lib64')]
        env['LD_LIBRARY_PATH'] = ':'.join(owned + [env.get('LD_LIBRARY_PATH', '')])
        commands = {
            'acoustic': [str(ROOT / 'build/bin/acoustic'), str(self.work / 'warmup'),
                         str(self.config), str(ROOT)],
            'llm': [str(ROOT / 'build/bin/duplex'), str(self.config), str(ROOT)],
        }
        for name, command in commands.items():
            stderr = (self.work / f'{name}.stderr').open('wb')
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=stderr, env=env, bufsize=0)
            stderr.close()
            self.procs[name] = proc
            thread = threading.Thread(target=self._read, args=(name, proc), daemon=True,
                                      name=f'coordination-{name}-stdout')
            thread.start()
            self.readers.append(thread)
        for name in self.procs:
            self.wait_event(lambda worker, event, name=name:
                            worker == name and event.get('type') == 'global_ready', 120)
        for name in self.procs:
            self.send(name, {'op': 'session_start', 'generation': self.generation,
                             'directory': str(self.work / 'utterance')})
        for name in self.procs:
            self.wait_event(lambda worker, event, name=name:
                            worker == name and event.get('type') == 'ready'
                            and event.get('generation') == self.generation, 60)

    def _read(self, name: str, proc: subprocess.Popen):
        try:
            assert proc.stdout is not None
            for raw in iter(proc.stdout.readline, b''):
                try:
                    event = json.loads(raw)
                except (ValueError, UnicodeError) as exc:
                    self.events.put((name, {'type': 'test_reader_error', 'message': str(exc),
                                            'raw': raw[:400].decode('utf-8', 'replace')}))
                    continue
                if name == 'llm' and event.get('generation') == self.generation:
                    kind = event.get('type')
                    if kind == 'speech_token':
                        self.send('acoustic', {'op': 'tokens', 'generation': self.generation,
                                               'tokens': [event['id']]})
                    elif kind == 'done':
                        self.llm_done = True
                        self.send('acoustic', {'op': 'text_end', 'generation': self.generation})
                self.events.put((name, event))
            code = proc.wait()
            self.events.put((name, {'type': 'test_worker_exit', 'exit_code': code}))
        except Exception as exc:
            self.events.put((name, {'type': 'test_reader_error', 'message': repr(exc)}))

    def send(self, name: str, command: dict):
        proc = self.procs[name]
        if proc.poll() is not None or proc.stdin is None:
            raise RuntimeError(f'{name} is not running (exit={proc.poll()})')
        line = (json.dumps(command, ensure_ascii=False) + '\n').encode()
        with self.write_locks[name]:
            proc.stdin.write(line)
            proc.stdin.flush()

    def wait_event(self, predicate, timeout: float):
        deadline = time.monotonic() + timeout
        while True:
            for index, item in enumerate(self.backlog):
                if predicate(*item):
                    return self.backlog.pop(index)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Native event timeout; backlog={self.backlog[-12:]}')
            try:
                item = self.events.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(f'Native event timeout; backlog={self.backlog[-12:]}') from exc
            if item[1].get('type') == 'test_worker_exit' or item[1].get('type') == 'test_reader_error':
                raise RuntimeError(f'Native {item[0]} worker failed: {item[1]}')
            if predicate(*item):
                return item
            self.backlog.append(item)

    def stop(self):
        for name, proc in self.procs.items():
            if proc.poll() is None:
                try:
                    self.send(name, {'op': 'cancel', 'generation': self.generation})
                except Exception:
                    pass
        for name, proc in self.procs.items():
            if proc.poll() is None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        for thread in self.readers:
            thread.join(timeout=2)


def main():
    config = Path(os.environ.get('COSYVOICE_CONFIG', ROOT / 'config/runtime.json')).resolve()
    check_config(config)
    temp_root = ROOT / 'tmp'
    temp_root.mkdir(exist_ok=True, mode=0o700)
    # Queue chunks stand in for upstream Qwen deltas. The first intentionally
    # undershoots the five-token native text group to trigger need_more_text.
    text_queue: queue.Queue[str | None] = queue.Queue()
    for chunk in (
        '你',
        '好，今天天气很好。',
        '我们一起出去散步吧。',
        '公园里的花开了，我们可以慢慢走一会儿。',
        '说完以后停下来。',
    ):
        text_queue.put(chunk)
    text_queue.put(None)

    with tempfile.TemporaryDirectory(prefix='coordination-', dir=temp_root) as temporary:
        work = Path(temporary)
        output = work / 'utterance'
        output.mkdir()
        pair = NativePair(config, work)
        sends: list[tuple[float, str]] = []
        need_events: list[dict] = []
        llm_timing: dict[int, dict] = {}
        flow_hifi_timing: dict[int, dict] = {}
        first_started = None
        first_started_event = None
        first_pcm = None
        first_pcm_event = None
        pcm_events: list[dict] = []
        input_ended = False
        pending_need = False
        completed = False

        def send_next_or_end():
            nonlocal input_ended
            try:
                chunk = text_queue.get_nowait()
            except queue.Empty:
                return False
            if chunk is None:
                if not input_ended:
                    pair.send('llm', {'op': 'text_end', 'generation': pair.generation})
                    sends.append((time.monotonic(), 'text_end'))
                    input_ended = True
                return True
            pair.send('llm', {'op': 'text_delta', 'generation': pair.generation,
                              'text': chunk})
            sends.append((time.monotonic(), 'text_delta'))
            return True

        try:
            pair.start()
            # Seed a deliberately incomplete group; then only feed more text in
            # response to need_more_text. This models a bounded upstream queue.
            if not send_next_or_end():
                raise AssertionError('Missing initial text fixture')
            while not completed:
                # The actual timeout is bounded below by the command's global
                # timeout and is intentionally generous for first-run GPU tactics.
                worker, event = pair.wait_event(lambda _worker, _event: True, 180)
                kind = event.get('type')
                if kind == 'llm_chunk_timing' and worker == 'llm':
                    llm_timing[event['chunk_index']] = event
                    print('[LLM] ' + json.dumps(event, ensure_ascii=False), flush=True)
                elif kind == 'need_more_text' and worker == 'llm':
                    cached = event.get('cached_text_tokens')
                    required = event.get('required_text_tokens')
                    if not isinstance(cached, int) or not isinstance(required, int):
                        raise AssertionError(f'Malformed need_more_text event: {event}')
                    if not 0 <= cached < required or required != 5:
                        raise AssertionError(f'need_more_text fired with enough text: {event}')
                    need_events.append(event)
                    pending_need = True
                    print('[EVENT] ' + json.dumps(event, ensure_ascii=False), flush=True)
                    if first_started is None or first_pcm is not None:
                        send_next_or_end()
                        pending_need = False
                elif kind == 'first_chunk_started' and worker == 'acoustic':
                    if first_started is not None:
                        raise AssertionError('first_chunk_started emitted more than once')
                    first_started = time.monotonic()
                    first_started_event = event
                    print('[EVENT] ' + json.dumps(event, ensure_ascii=False), flush=True)
                elif kind == 'pcm_chunk' and worker == 'acoustic':
                    pcm_events.append(event)
                    flow_hifi_timing[event['index']] = event
                    chunk_path = output / f"chunk_{event['index']}.wav"
                    if not chunk_path.is_file():
                        raise AssertionError(f'PCM event has no native WAV: {event}')
                    with wave.open(str(chunk_path), 'rb') as wav:
                        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                                wav.getnframes()) != (1, 2, 24000, event['samples']):
                            raise AssertionError(f'Invalid native PCM chunk: {event}')
                    if first_pcm is None:
                        first_pcm = time.monotonic()
                        first_pcm_event = event
                        if first_started is None or first_pcm < first_started:
                            raise AssertionError('First PCM arrived without prior first_chunk_started')
                        if any(first_started < at < first_pcm and what == 'text_delta'
                               for at, what in sends):
                            raise AssertionError('Upstream text was sent during first acoustic inference')
                        print('[EVENT] first pcm ' + json.dumps(event, ensure_ascii=False), flush=True)
                        if pending_need:
                            send_next_or_end()
                            pending_need = False
                elif kind == 'done' and worker == 'acoustic':
                    if first_pcm is None:
                        raise AssertionError('Acoustic worker completed without first PCM')
                    if event['samples'] != event['generated_tokens'] * 960:
                        raise AssertionError(f'Sample/token count mismatch: {event}')
                    completed = True
                    break
                elif kind == 'error':
                    raise RuntimeError(f'{worker} reported native error: {event}')
                elif kind == 'done' and worker == 'llm':
                    # The reader forwards LLM done to acoustic text_end.
                    continue
                elif kind in ('ready', 'global_ready', 'input_credit', 'speech_token', 'reset',
                              'forward', 'logits', 'selection', 'wait_fill', 'text_ids', 'eos',
                              'reference_prefill', 'reference_pending', 'cancelled'):
                    continue
            if not completed:
                raise TimeoutError('Native coordination request did not finish')
            if not need_events:
                raise AssertionError('No need_more_text event observed')
            if first_started is None or first_pcm_event is None:
                raise AssertionError('Missing first acoustic chunk coordination')
            result = {
                'passed': True,
                'mode': 'native_workers_with_bounded_fake_upstream_text_queue',
                'need_more_text_count': len(need_events),
                'need_more_text_payloads_valid': True,
                'first_chunk_started_count': 1,
                'first_chunk_started_before_first_pcm': True,
                'no_text_delta_during_first_acoustic_inference': True,
                'first_pcm_samples': first_pcm_event['samples'],
                'pcm_chunks': len(pcm_events),
                'samples': event['samples'],
                'generated_tokens': event['generated_tokens'],
                'workers': {name: {'pid': proc.pid, 'returncode': proc.poll()}
                            for name, proc in pair.procs.items()},
                'need_more_text_events': need_events,
                'llm_chunk_timing': llm_timing,
                'flow_hifi_timing': {index: {'flow_ms': event.get('flow_ms'),
                                             'hifi_ms': event.get('hifi_ms'),
                                             'chunk_wall_ms': event.get('elapsed_ms'),
                                             'audio_ms': event.get('duration_seconds', 0) * 1000}
                                     for index, event in flow_hifi_timing.items()},
                'first_chunk_event': first_started_event,
            }
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        finally:
            pair.stop()


if __name__ == '__main__':
    main()
