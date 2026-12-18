#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native Qwen text streaming -> CosyVoice websocket, without HTTP or playback."""
import argparse
import asyncio
import contextlib
import json
import math
import queue
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from edge_llm import EdgeLLM


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def wall_stamp(ns=None):
    """System clock for cross-service correlation; durations use perf_counter."""
    ns = time.time_ns() if ns is None else ns
    return {'at': datetime.fromtimestamp(ns / 1_000_000_000, timezone.utc).astimezone().isoformat(timespec='milliseconds'),
            'unix_ms': ns // 1_000_000}


class Bridge:
    def __init__(self, model, tts_url, *, timeout=30, start_options=None, timing_log=None):
        self.model = model
        self.tts_url = tts_url
        self.timeout = timeout
        self.start_options = start_options or {}
        self.active = False
        self.timing_log = timing_log

    def validate(self, j):
        allowed = {'op', 'request_id', 'text', 'prompt', 'temperature', 'top_p', 'top_k', 'max_new_tokens'}
        if not isinstance(j, dict) or j.get('op') != 'start' or set(j) - allowed:
            raise ValueError('Expected start object; unknown op/fields')
        rid = j.get('request_id')
        if not isinstance(rid, str) or not 1 <= len(rid) <= 128:
            raise ValueError('request_id must be a nonempty string of at most 128 characters')
        if ('text' in j) == ('prompt' in j):
            raise ValueError('Supply exactly one of text or prompt')
        text = j.get('text', j.get('prompt'))
        if not isinstance(text, str) or not text.strip() or len(text) > 32768:
            raise ValueError('text/prompt must be nonempty and at most 32768 characters')
        text.encode('utf-8')
        opts = {k: j[k] for k in ('temperature', 'top_p', 'top_k', 'max_new_tokens') if k in j}
        for key, upper in (('temperature', 10), ('top_p', 1)):
            v = opts.get(key, .7 if key == 'temperature' else .9)
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= upper:
                raise ValueError(f'Invalid {key}')
        for key, upper, default in (('top_k', 1024, 50),
                                    ('max_new_tokens', min(4096, self.model.max_context_tokens), 256)):
            v = opts.get(key, default)
            if type(v) is not int or not 1 <= v <= upper:
                raise ValueError(f'{key} must be an integer in [1, {upper}]')
        return rid, text, opts

    async def handle(self, ws):
        if ws.request.path != '/chat':
            await ws.close(1008, 'Use /chat')
            return
        task = None
        stop = None
        send_lock = asyncio.Lock()
        session = self.model.new_session()

        async def emit(value):
            async with send_lock:
                await asyncio.wait_for(ws.send(encode(value)), 5)

        try:
            async for raw in ws:
                received_clock = wall_stamp()
                try:
                    if not isinstance(raw, str):
                        raise ValueError('JSON text required')
                    j = json.loads(raw)
                    if isinstance(j, dict) and j == {'op': 'cancel'}:
                        if task and not task.done():
                            stop.set()
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
                        else:
                            raise ValueError('No active request')
                        continue
                    rid, text, opts = self.validate(j)
                    if self.active:
                        await emit({'type': 'error', 'code': 'busy', 'request_id': rid})
                        continue
                    self.active = True
                    stop = threading.Event()
                    opts['history'] = session
                    task = asyncio.create_task(self.request(ws, send_lock, emit, rid, text, opts, stop, received_clock))
                except (ValueError, UnicodeError) as exc:
                    await emit({'type': 'error', 'code': 'invalid_input', 'message': str(exc)})
        except ConnectionClosed:
            pass
        finally:
            if task and not task.done():
                stop.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def request(self, ws, send_lock, emit, rid, text, opts, stop, received_clock=None):
        tasks = []
        worker = None
        tts = None
        chunks = queue.Queue(8)
        ready = asyncio.Event()
        ended = asyncio.Event()
        completed = False
        completion_frame = None
        started = time.perf_counter()
        stamps = {}
        wall_stamps = {}
        stats = {'request_id': rid, 'started_at': datetime.now(timezone.utc).isoformat(),
                 'status': 'running', 'text_chunks': 0, 'text_chars': 0, 'audio_bytes': 0,
                 'request_received': received_clock or wall_stamp()}

        def mark(name):
            if name not in stamps:
                stamps[name] = time.perf_counter()
                wall_stamps[name] = wall_stamp()

        request_line = encode({'type': 'request_received', 'request_id': rid, **stats['request_received']})
        print(request_line, flush=True)
        if self.timing_log:
            with open(self.timing_log, 'a', encoding='utf-8') as log:
                log.write(request_line + '\n')

        def produce():
            iterator = self.model.stream_generate(text, cancel_event=stop, **opts)
            try:
                for chunk in iterator:
                    generated_at = time.perf_counter()
                    generated_clock = wall_stamp()
                    while not stop.is_set():
                        try:
                            chunks.put((chunk, generated_at, generated_clock), timeout=.05)
                            break
                        except queue.Full:
                            pass
                    if stop.is_set():
                        break
            except BaseException as exc:
                while not stop.is_set():
                    try:
                        chunks.put(exc, timeout=.05)
                        break
                    except queue.Full:
                        pass
            finally:
                iterator.close()

        def pop():
            try:
                return chunks.get(timeout=.1)
            except queue.Empty:
                return None

        async def receive():
            nonlocal completion_frame
            previous_audio_at = None
            async for raw in tts:
                received_at = time.perf_counter()
                received_clock = wall_stamp()
                j = json.loads(raw) if isinstance(raw, str) else None
                kind = j.get('type') if isinstance(j, dict) else None
                if kind == 'done':
                    mark('tts_done')
                    if not ended.is_set():
                        raise RuntimeError('TTS completed before text_end')
                    j['bridge_timing'] = {'received_ms': round((received_at - started) * 1000, 3), 'received': received_clock}
                    completion_frame = encode(j)
                    return
                if kind == 'audio':
                    # Read the binary payload before annotating metadata: the useful
                    # arrival time is when PCM bytes, not only their header, are available.
                    pcm = await asyncio.wait_for(tts.recv(), self.timeout)
                    if not isinstance(pcm, bytes):
                        raise RuntimeError('Expected binary audio frame after metadata')
                    audio_at = time.perf_counter()
                    audio_clock = wall_stamp()
                    mark('first_audio')
                    stats['audio_bytes'] += len(pcm)
                    j['bridge_timing'] = {
                        'metadata_received': received_clock,
                        'pcm_received': audio_clock,
                        'metadata_received_ms': round((received_at - started) * 1000, 3),
                        'pcm_received_ms': round((audio_at - started) * 1000, 3),
                        'chunk_interval_ms': round((audio_at - previous_audio_at) * 1000, 3) if previous_audio_at is not None else None,
                    }
                    previous_audio_at = audio_at
                    line = encode(j)
                    print(line, flush=True)
                    if self.timing_log:
                        try:
                            with open(self.timing_log, 'a', encoding='utf-8') as log:
                                log.write(line + '\n')
                        except OSError as exc:
                            print(f'Timing log write failed: {exc}', flush=True)
                    async with send_lock:
                        await asyncio.wait_for(ws.send(line), 5)
                        await asyncio.wait_for(ws.send(pcm), 5)
                    continue
                async with send_lock:
                    await asyncio.wait_for(ws.send(raw), 5)
                if kind == 'ready':
                    mark('tts_ready')
                    ready.set()
                elif kind in ('error', 'cancelled'):
                    raise RuntimeError('TTS failed: ' + str(j))
            raise RuntimeError('TTS disconnected before done')

        async def send_text():
            nonlocal worker
            await asyncio.wait_for(ready.wait(), self.timeout)
            mark('generation_start')
            worker = threading.Thread(target=produce, name='qwen-stream')
            worker.start()
            units = 0
            while True:
                chunk = await asyncio.to_thread(pop)
                if chunk is None:
                    if worker is not None and not worker.is_alive():
                        raise RuntimeError('Native stream ended unexpectedly')
                    continue
                if isinstance(chunk, BaseException):
                    raise chunk
                chunk, generated_at, generated_clock = chunk
                if chunk.text:
                    units += len(chunk.text)
                    if units > 4096:
                        raise RuntimeError('TTS text capacity exceeded')
                    for start in range(0, len(chunk.text), 2048):
                        delta = chunk.text[start:start + 2048]
                        mark('first_text')
                        stats['text_chunks'] += 1
                        stats['text_chars'] += len(delta)
                        await asyncio.wait_for(tts.send(encode({'op': 'text_delta', 'text': delta})), 5)
                        sent_at = time.perf_counter()
                        timing = {
                            'generated': generated_clock,
                            'tts_send_completed': wall_stamp(),
                            'generated_ms': round((generated_at - stamps['generation_start']) * 1000, 3),
                            'request_elapsed_ms': round((generated_at - started) * 1000, 3),
                            'sent_ms': round((sent_at - started) * 1000, 3),
                            'queue_and_tts_send_ms': round((sent_at - generated_at) * 1000, 3),
                        }
                        event = {'type': 'text_delta', 'request_id': rid,
                                 'seq': stats['text_chunks'], 'text': delta, 'timing': timing}
                        line = encode(event)
                        print(line, flush=True)
                        if self.timing_log:
                            try:
                                with open(self.timing_log, 'a', encoding='utf-8') as log:
                                    log.write(line + '\n')
                            except OSError as exc:
                                print(f'Timing log write failed: {exc}', flush=True)
                        await emit(event)
                if chunk.finished:
                    mark('text_end')
                    stats['finish_reason'] = chunk.reason.name
                    reason = chunk.reason.name
                    if reason != 'END_ID':
                        await emit({'type': 'error', 'code': 'truncated' if reason == 'LENGTH' else 'generation_failed',
                                    'request_id': rid, 'finish_reason': reason, 'complete': False})
                        raise RuntimeError('Native generation did not reach EOS: ' + reason)
                    if not units:
                        raise RuntimeError('Empty generated utterance')
                    ended.set()
                    await asyncio.wait_for(tts.send(encode({'op': 'text_end'})), 5)
                    await emit({'type': 'text_end', 'request_id': rid, 'finish_reason': reason, 'complete': True,
                                'clock': wall_stamp()})
                    return

        try:
            tts = await connect(self.tts_url, open_timeout=5, close_timeout=2,
                                max_size=4 * 1024 * 1024, max_queue=8, write_limit=65536)
            await asyncio.wait_for(tts.send(encode({**self.start_options, 'op': 'start', 'request_id': rid})), 5)
            tasks = [asyncio.create_task(receive()), asyncio.create_task(send_text())]
            await asyncio.wait_for(asyncio.gather(*tasks), 180)
            completed = True
            stats['status'] = 'done'
        except asyncio.CancelledError:
            stats['status'] = 'cancelled'
            with contextlib.suppress(Exception):
                await emit({'type': 'cancelled', 'request_id': rid, 'complete': False})
        except Exception as exc:
            stats['status'] = 'error'
            stats['error'] = str(exc)
            with contextlib.suppress(Exception):
                await emit({'type': 'error', 'code': 'bridge_error', 'request_id': rid,
                            'message': str(exc), 'complete': False})
        finally:
            stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if tts is not None:
                if not completed:
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(tts.send(encode({'op': 'cancel'})), 1)
                await tts.close()
            if worker is not None:
                await asyncio.to_thread(worker.join)
            self.active = False
            stats['finished'] = wall_stamp()
            stats['stage_clocks'] = wall_stamps
            stats['total_ms'] = round((time.perf_counter() - started) * 1000, 3)
            for name in ('tts_ready', 'generation_start', 'first_text', 'text_end', 'first_audio', 'tts_done'):
                stats[name + '_ms'] = round((stamps[name] - started) * 1000, 3) if name in stamps else None
            for label, begin, end in (('llm_ttft_ms', 'generation_start', 'first_text'),
                                      ('llm_total_ms', 'generation_start', 'text_end')):
                stats[label] = round((stamps[end] - stamps[begin]) * 1000, 3) if begin in stamps and end in stamps else None
            line = encode({'type': 'request_timing', **stats})
            print(line, flush=True)
            if self.timing_log:
                try:
                    with open(self.timing_log, 'a', encoding='utf-8') as log:
                        log.write(line + '\n')
                except OSError as exc:
                    print(f'Timing log write failed: {exc}', flush=True)
            if completed and completion_frame is not None:
                async with send_lock:
                    await asyncio.wait_for(ws.send(completion_frame), 5)


async def main(args):
    # Engine construction and graph capture finish before accepting requests.
    with EdgeLLM() as model:
        options = json.loads(args.tts_start_options)
        if not isinstance(options, dict) or set(options) & {'op', 'request_id'}:
            raise ValueError('tts-start-options must be an object without op/request_id')
        if args.timing_log:
            Path(args.timing_log).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        bridge = Bridge(model, args.tts_url, start_options=options, timing_log=args.timing_log)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        async with serve(bridge.handle, args.host, args.port, max_size=65536,
                         max_queue=8, write_limit=65536, close_timeout=2):
            print(f'Listening ws://{args.host}:{args.port}/chat; model_loads={model.load_count}', flush=True)
            await stop.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--tts-url', default='ws://127.0.0.1:8767/tts')
    parser.add_argument('--timing-log', default=str(Path(__file__).resolve().parent / 'logs/request_timings.jsonl'),
                        help='Append per-request timing JSONL; empty string disables file logging')
    parser.add_argument('--tts-start-options', default='{}', help='Operator-configured options supported by your TTS endpoint')
    asyncio.run(main(parser.parse_args()))
