#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Standalone native synthesis (no server/socket required); optional existing WebSocket URI."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import struct
import time
import wave
import sys

import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def native_synthesize(args):
    from runtime_config import check_config
    from server import Service, CONFIG
    check_config(CONFIG)
    (ROOT / 'tmp').mkdir(exist_ok=True, mode=0o700)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    service = Service()

    class LocalSocket:
        def __init__(self):
            self.result = asyncio.get_running_loop().create_future()
            self.samples = self.seq = self.square = 0
            self.pending = None
            self.first = None
            self.started = time.monotonic()

        async def send(self, payload):
            if isinstance(payload, str):
                event = json.loads(payload)
                if event['type'] == 'ready':
                    # run() sets ready first; queue original incremental inputs unchanged.
                    for text in args.text:
                        service.current.accept({'op': 'text_delta', 'text': text})
                    service.current.accept({'op': 'text_end'})
                elif event['type'] == 'audio':
                    if event['seq'] != self.seq or event['sample_start'] != self.samples:
                        raise RuntimeError('PCM sequence mismatch')
                    self.pending = event
                elif event['type'] in ('done', 'error', 'cancelled'):
                    if not self.result.done():
                        self.result.set_result(event)
            else:
                if self.pending is None or len(payload) != self.pending['samples'] * 2:
                    raise RuntimeError('PCM payload mismatch')
                if self.first is None:
                    self.first = (time.monotonic() - self.started) * 1000
                audio.writeframes(payload)
                self.samples += len(payload) // 2
                self.square += sum(x * x for (x,) in struct.iter_unpack('<h', payload))
                self.seq += 1
                self.pending = None

    from server import Request
    request = None
    try:
        with output.open('xb') as destination, wave.open(destination, 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            await service.startup()
            socket = LocalSocket()
            service.generation = 1
            request = Request(service, socket, 'standalone-infer', 1)
            service.current = request
            request.task = asyncio.create_task(request.run())
            terminal = await socket.result
            await request.task
            if terminal['type'] != 'done' or socket.samples != terminal['samples'] or not socket.samples:
                raise RuntimeError(terminal)
            if socket.samples != terminal['generated_tokens'] * 960:
                raise RuntimeError('Incomplete token/sample count')
            rms = math.sqrt(socket.square / socket.samples) / 32768
            if not math.isfinite(rms) or rms <= 0:
                raise RuntimeError('Nonfinite or silent audio')
            print(json.dumps({'output': str(output), 'samples': socket.samples, 'rms': rms,
                              'first_pcm_ms': socket.first, 'workers': service.health}), flush=True)
    finally:
        if request is not None and not request.task.done():
            request.abort('cancelled', 'Standalone inference cleanup')
            try:
                await asyncio.wait_for(request.task, 35)
            except asyncio.TimeoutError:
                request.task.cancel()
                await asyncio.gather(request.task, return_exceptions=True)
        # Only Service's two directly owned workers are terminated here.
        await service.close()


async def synthesize(args):
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation: never overwrite a listening sample from an earlier run.
    with output.open('xb') as destination:
        with wave.open(destination, 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            async with websockets.connect(args.uri, max_size=1 << 20) as ws:
                begun = time.monotonic()
                await ws.send(json.dumps({'op': 'start', 'request_id': 'standalone-infer'}))
                ready = json.loads(await ws.recv())
                if ready['type'] != 'ready':
                    raise RuntimeError(ready)
                print(json.dumps(ready, ensure_ascii=False), flush=True)
                for text in args.text:
                    await ws.send(json.dumps({'op': 'text_delta', 'text': text}, ensure_ascii=False))
                await ws.send('{"op":"text_end"}')
                samples = seq = 0
                square = 0
                first = None
                while True:
                    event = json.loads(await ws.recv())
                    if event['type'] == 'audio':
                        if event['seq'] != seq or event['sample_start'] != samples:
                            raise RuntimeError('PCM sequence mismatch')
                        pcm = await ws.recv()
                        if not isinstance(pcm, bytes) or len(pcm) != event['samples'] * 2:
                            raise RuntimeError('PCM payload mismatch')
                        if first is None:
                            first = (time.monotonic() - begun) * 1000
                        square += sum(x * x for (x,) in struct.iter_unpack('<h', pcm))
                        audio.writeframes(pcm)
                        samples += len(pcm) // 2
                        seq += 1
                    elif event['type'] == 'done':
                        if samples != event['samples'] or samples != event['generated_tokens'] * 960 or not samples:
                            raise RuntimeError('Incomplete PCM/token count')
                        rms = math.sqrt(square / samples) / 32768
                        if not math.isfinite(rms) or rms <= 0:
                            raise RuntimeError('Non-finite or silent audio')
                        print(json.dumps({'output': str(output), 'samples': samples, 'rms': rms,
                                          'first_pcm_ms': first, 'total_ms': (time.monotonic() - begun) * 1000}), flush=True)
                        return
                    else:
                        raise RuntimeError(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', nargs='+', help='Ordered text chunks (no extra separator)')
    parser.add_argument('--output', default='response.wav')
    parser.add_argument('--uri', help='Optional existing WebSocket service; omitted means own native workers')
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    action = synthesize(args) if args.uri else native_synthesize(args)
    asyncio.run(asyncio.wait_for(action, args.timeout))


if __name__ == '__main__':
    main()
