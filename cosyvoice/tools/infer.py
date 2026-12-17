#!/usr/bin/env python3
"""Synthesize text locally through native workers; no Qwen or WebSocket dependency."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys
import wave

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'system'))
from speech_system import NativeTTS


async def synthesize(args):
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tts = NativeTTS(timeout=args.timeout)
    consumer = None
    try:
        # Reserve the output before loading models; never overwrite existing audio.
        with output.open('xb') as destination:
            await tts.start()
            request = await tts.begin()

            async def consume():
                while True:
                    event = await request['audio'].get()
                    if event is None:
                        return
                    print(json.dumps(event, ensure_ascii=False), flush=True)

            consumer = asyncio.create_task(consume())

            async def generate():
                for text in args.text:
                    await tts.command('llm', {'op': 'text_delta', 'generation': request['g'], 'text': text})
                await tts.command('llm', {'op': 'text_end', 'generation': request['g']})
                await tts.ack('llm', 'done', request['g'])
                done = await tts.ack('acoustic', 'done', request['g'])
                await request['audio'].put(None)
                await consumer
                source = request['directory'] / 'all.wav'
                with wave.open(str(source), 'rb') as audio:
                    if audio.getframerate() != 24000 or audio.getnchannels() != 1:
                        raise RuntimeError('Unexpected audio format')
                    if audio.getnframes() != done['samples'] or not done['samples']:
                        raise RuntimeError('Empty or incomplete audio')
                with source.open('rb') as audio:
                    shutil.copyfileobj(audio, destination)
                print(f"Saved {done['samples']} samples to {output}", flush=True)

            generation = asyncio.create_task(generate())
            try:
                completed, _ = await asyncio.wait(
                    [generation, request['error']], return_when=asyncio.FIRST_COMPLETED)
                if request['error'] in completed:
                    raise request['error'].result()
                await generation
            finally:
                generation.cancel()
                await asyncio.gather(generation, return_exceptions=True)
    finally:
        if consumer is not None:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
        await tts.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', nargs='+', help='Text chunks sent in order (concatenated without extra spaces)')
    parser.add_argument('--output', default='response.wav')
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(synthesize(args), args.timeout))


if __name__ == '__main__':
    main()
