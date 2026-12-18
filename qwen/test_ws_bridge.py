#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU + mock CosyVoice integration. Never contacts the real TTS endpoint."""
import asyncio
import json
import time

from websockets.asyncio import client, server

from edge_llm import EdgeLLM
from ws_bridge import Bridge


async def main():
    records = []
    mode = 'normal'

    async def mock(ws):
        start = json.loads(await ws.recv())
        assert start['op'] == 'start'
        record = {'rid': start['request_id'], 'deltas': [], 'cancel': False}
        records.append(record)
        await asyncio.sleep(.15)
        record['ready'] = time.monotonic()
        await ws.send(json.dumps({'type': 'ready', 'request_id': start['request_id'], 'mock': True}))
        try:
            async for raw in ws:
                j = json.loads(raw)
                if j['op'] == 'text_delta':
                    assert time.monotonic() >= record['ready']
                    record['deltas'].append((time.monotonic(), j['text']))
                    if len(record['deltas']) == 1:
                        record['generations_at_first_delta'] = model.generation_count
                    if mode == 'fail':
                        await ws.send(json.dumps({'type': 'error', 'code': 'mock_failure'}))
                        continue
                    if len(record['deltas']) == 1:
                        metadata = {'type': 'audio', 'request_id': start['request_id'], 'seq': 0,
                                    'bytes': 4, 'sample_rate': 24000, 'format': 'pcm_s16le', 'mock': True}
                        await ws.send(json.dumps(metadata))
                        await ws.send(b'\x00\x01\x02\x03')
                elif j['op'] == 'text_end':
                    record['end'] = time.monotonic()
                    await ws.send(json.dumps({'type': 'done', 'request_id': start['request_id'], 'complete': True}))
                elif j['op'] == 'cancel':
                    record['cancel'] = True
                    return
                else:
                    raise AssertionError(j)
        except Exception:
            pass

    model = EdgeLLM()
    bridge = None
    async with server.serve(mock, '127.0.0.1', 0) as tts:
        port = tts.sockets[0].getsockname()[1]
        bridge = Bridge(model, f'ws://127.0.0.1:{port}/tts')
        async with server.serve(bridge.handle, '127.0.0.1', 0) as qwen:
            qport = qwen.sockets[0].getsockname()[1]
            url = f'ws://127.0.0.1:{qport}/chat'
            async with client.connect(url) as ws:
                for bad in ('{', '[]', '{"op":"start","request_id":"bad","text":5}',
                            '{"op":"start","request_id":"bad","text":"x","temperature":0}'):
                    await ws.send(bad)
                    assert json.loads(await ws.recv())['code'] == 'invalid_input'
                for rid in ('first', 'second'):
                    await ws.send(json.dumps({'op': 'start', 'request_id': rid,
                                              'text': '请用两句话介绍中国的茶文化。', 'top_k': 1,
                                              'max_new_tokens': 256}))
                    deltas = []
                    audio = False
                    ended = False
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), 90)
                        assert isinstance(raw, str)
                        j = json.loads(raw)
                        if j['type'] == 'audio':
                            assert j['bytes'] == 4 and j['mock'] is True
                            assert await ws.recv() == b'\x00\x01\x02\x03'
                            audio = True
                        elif j['type'] == 'text_delta':
                            assert '�' not in j['text']
                            deltas.append(j['text'])
                        elif j['type'] == 'text_end':
                            assert j['complete'] is True
                            ended = True
                        elif j['type'] == 'done':
                            break
                        elif j['type'] == 'error':
                            raise AssertionError(j)
                    assert len(deltas) >= 2 and ended and audio
                    r = records[-1]
                    assert r['deltas'][1][0] < r['end']
                    assert r['generations_at_first_delta'] < model.generation_count
                    print(json.dumps({'test': rid, 'deltas': len(deltas),
                                      'first_to_end_ms': (r['end']-r['deltas'][0][0])*1000,
                                      'text': ''.join(deltas)}, ensure_ascii=False), flush=True)
                # Truncation must never send downstream text_end.
                await ws.send(json.dumps({'op': 'start', 'request_id': 'short', 'text': '详细介绍中国历史',
                                          'max_new_tokens': 1, 'top_k': 1}))
                while True:
                    j = json.loads(await asyncio.wait_for(ws.recv(), 30))
                    if j['type'] == 'audio':
                        await ws.recv()
                    assert j['type'] != 'text_end'
                    if j.get('code') == 'bridge_error':
                        break
                while bridge.active:
                    await asyncio.sleep(.01)
                assert 'end' not in records[-1]
                # Cancellation while actively generating.
                await ws.send(json.dumps({'op': 'start', 'request_id': 'cancel', 'text': '详细介绍中国历史',
                                          'max_new_tokens': 1024}))
                while True:
                    j = json.loads(await asyncio.wait_for(ws.recv(), 30))
                    if j['type'] == 'audio':
                        await ws.recv()
                    if j['type'] == 'text_delta':
                        break
                async with client.connect(url) as other:
                    await other.send(json.dumps({'op': 'start', 'request_id': 'busy', 'text': '你好'}))
                    assert json.loads(await other.recv())['code'] == 'busy'
                await ws.send('{"op":"cancel"}')
                while True:
                    raw = await asyncio.wait_for(ws.recv(), 30)
                    if isinstance(raw, bytes):
                        continue
                    if json.loads(raw)['type'] == 'cancelled':
                        break
                while bridge.active:
                    await asyncio.sleep(.01)
                mode = 'fail'
                await ws.send(json.dumps({'op': 'start', 'request_id': 'fail', 'text': '详细介绍中国历史'}))
                while True:
                    j = json.loads(await asyncio.wait_for(ws.recv(), 30))
                    if j.get('code') == 'bridge_error':
                        break
                while bridge.active:
                    await asyncio.sleep(.01)
            mode = 'normal'
            # Connection-scoped history, never global model history or request_id.
            async def chat(ws, text, rid):
                await ws.send(json.dumps({'op': 'start', 'request_id': rid, 'text': text,
                                          'top_k': 1, 'max_new_tokens': 128}))
                answer = []
                while True:
                    raw = await asyncio.wait_for(ws.recv(), 90)
                    if isinstance(raw, bytes):
                        continue
                    event = json.loads(raw)
                    if event['type'] == 'text_delta':
                        answer.append(event['text'])
                    elif event['type'] == 'error':
                        raise AssertionError(event)
                    elif event['type'] == 'done':
                        return ''.join(answer)

            async with client.connect(url) as first_session, client.connect(url) as second_session:
                await chat(first_session, '记住：我的秘密代号是蓝鲸7429。只回复“记住了”。', 'same-id')
                remembered = await chat(first_session, '我的秘密代号是什么？只回答代号。', 'followup-id')
                isolated = await chat(second_session, '我的秘密代号是什么？只回答代号。', 'same-id')
                assert '7429' in remembered, remembered
                assert '7429' not in isolated, isolated
                print(json.dumps({'test': 'ws_session_isolation', 'remembered': remembered,
                                  'isolated': isolated}, ensure_ascii=False), flush=True)
            async with client.connect(url) as disconnected:
                await disconnected.send(json.dumps({'op': 'start', 'request_id': 'disconnect',
                                                     'text': '详细介绍中国历史', 'max_new_tokens': 1024}))
                while True:
                    raw = await asyncio.wait_for(disconnected.recv(), 30)
                    if isinstance(raw, str) and json.loads(raw)['type'] == 'text_delta':
                        break
            async with asyncio.timeout(10):
                while bridge.active:
                    await asyncio.sleep(.01)
            assert model.load_count == 1
            print(json.dumps({'passed': True, 'model_loads': model.load_count,
                              'generations': model.generation_count,
                              'tests': ['malformed', 'sequential', 'UTF8', 'audio_binary_metadata',
                                        'ready_handshake', 'live_deltas', 'truncation', 'busy', 'cancel', 'TTS_failure', 'disconnect', 'delta_before_native_return']}), flush=True)
    model.close()


if __name__ == '__main__':
    asyncio.run(main())
