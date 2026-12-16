#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print streamed text and metadata; optionally save raw PCM (no playback)."""
import argparse
import asyncio
import json

from websockets.asyncio import client


async def main(args):
    output = open(args.pcm, 'wb') if args.pcm else None
    player = None
    playback_format = None
    try:
        async with client.connect(args.url, max_queue=8) as ws:
            await ws.send(json.dumps({'op': 'start', 'request_id': args.request_id,
                                      'text': args.text, 'max_new_tokens': args.max_new_tokens}))
            async for raw in ws:
                if isinstance(raw, bytes):
                    if output:
                        output.write(raw)
                    if args.play:
                        if player is None:
                            raise RuntimeError('Audio bytes arrived before supported audio metadata')
                        player.stdin.write(raw)
                        await player.stdin.drain()
                    continue
                event = json.loads(raw)
                if args.play and event.get('type') == 'audio':
                    fmt = (event.get('format'), event.get('sample_rate'), event.get('channels'))
                    if fmt[0] != 'pcm_s16le' or not isinstance(fmt[1], int) or not 8000 <= fmt[1] <= 192000 or fmt[2] not in (1, 2):
                        raise RuntimeError(f'Unsupported playback format: {fmt}')
                    if player is None:
                        command = ['aplay', '-q', '-t', 'raw', '-f', 'S16_LE',
                                   '-r', str(fmt[1]), '-c', str(fmt[2])]
                        if args.audio_device:
                            command.extend(['-D', args.audio_device])
                        player = await asyncio.create_subprocess_exec(
                            *command, stdin=asyncio.subprocess.PIPE)
                        playback_format = fmt
                    elif fmt != playback_format:
                        raise RuntimeError('Audio format changed within the response')
                if event.get('type') == 'text_delta':
                    if args.timings:
                        print('\n' + raw, flush=True)
                    else:
                        print(event['text'], end='', flush=True)
                else:
                    print('\n' + raw, flush=True)
                if event.get('type') in ('done', 'cancelled', 'error'):
                    break
    finally:
        if output:
            output.close()
        if player is not None:
            player.stdin.close()
            try:
                await asyncio.wait_for(player.wait(), timeout=15)
            except asyncio.TimeoutError:
                player.terminate()
                await player.wait()
            if player.returncode:
                print(f'Audio player exited with status {player.returncode}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    parser.add_argument('--url', default='ws://127.0.0.1:8766/chat')
    parser.add_argument('--request-id', default='example-1')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--timings', action='store_true', help='Print each text delta with server generation/send timings')
    parser.add_argument('--play', action='store_true', help='Stream PCM to local aplay (alsa-utils required)')
    parser.add_argument('--audio-device', help='Optional ALSA playback device, for example plughw:1,0')
    parser.add_argument('--pcm', help='Optional output raw PCM file; inspect audio metadata for format')
    asyncio.run(main(parser.parse_args()))
