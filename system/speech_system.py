"""Local persistent Qwen -> CosyVoice pipeline; no sockets or network services."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import sys
import tempfile
import threading
import time
import wave

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent
QWEN = Path(os.environ.get('QWEN_ROOT', PROJECT / 'qwen')).expanduser().resolve()
MODEL = Path(os.environ.get('EDGELLM_MODEL_DIR', PROJECT / 'models/qwen/llm/engine')).expanduser().resolve()
COSY = Path(os.environ.get('COSYVOICE_ROOT', PROJECT / 'cosyvoice')).expanduser().resolve()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeTTS:
    """Retain the existing C++ CUDA owners; communicate over anonymous pipes."""

    def __init__(self, root=COSY, config=None, timeout=180):
        self.root = Path(root).resolve()
        self.config = Path(config or os.environ.get('COSYVOICE_CONFIG', self.root / 'config/runtime.json')).resolve()
        self.timeout = timeout
        self.procs = {}
        self.tasks = []
        self.waiters = {}
        self.health = {}
        self.generation = 0
        self.current = None
        self.failure = None
        self.directory = None
        self.credit = asyncio.Event()
        self.credit.set()
        self.locks = {w: asyncio.Lock() for w in ('llm', 'acoustic')}

    async def command(self, worker, message):
        if self.failure:
            raise RuntimeError(self.failure)
        if worker == 'llm' and message['op'] in ('text_delta', 'text_end'):
            await asyncio.wait_for(self.credit.wait(), self.timeout)
            self.credit.clear()
        async with self.locks[worker]:
            p = self.procs[worker]
            p.stdin.write((json.dumps(message, ensure_ascii=False) + '\n').encode())
            await asyncio.wait_for(p.stdin.drain(), 5)

    def future(self, worker, kind, generation):
        key = (worker, kind, generation)
        if key not in self.waiters:
            self.waiters[key] = asyncio.get_running_loop().create_future()
        return self.waiters[key]

    async def ack(self, worker, kind, generation):
        if self.failure:
            raise RuntimeError(self.failure)
        return await asyncio.wait_for(asyncio.shield(self.future(worker, kind, generation)), self.timeout)

    async def pump(self, worker):
        try:
            p = self.procs[worker]
            while raw := await p.stdout.readline():
                event = json.loads(raw)
                kind, g = event['type'], event['generation']
                if kind == 'input_credit':
                    self.credit.set()
                    continue
                if kind == 'global_ready':
                    self.health[worker] = event
                if kind in ('global_ready', 'ready', 'cancelled', 'done'):
                    f = self.future(worker, kind, g)
                    if not f.done():
                        f.set_result(event)
                request = self.current
                if request is None or g != request['g'] or request['stopping']:
                    continue
                if kind == 'error':
                    if not request['error'].done():
                        request['error'].set_result(RuntimeError(event.get('message', 'Native worker failed')))
                elif worker == 'llm' and kind == 'speech_token':
                    await self.command('acoustic', {'op': 'tokens', 'generation': g, 'tokens': [event['id']]})
                elif worker == 'llm' and kind == 'done':
                    await self.command('acoustic', {'op': 'text_end', 'generation': g})
                elif kind == 'pcm_chunk':
                    await asyncio.wait_for(request['audio'].put(event), self.timeout)
            raise RuntimeError(f'{worker} exited with code {await p.wait()}')
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failure = f'{worker}: {exc}'
            if self.current and not self.current['error'].done():
                self.current['error'].set_result(RuntimeError(self.failure))
            for f in self.waiters.values():
                if not f.done():
                    f.set_exception(RuntimeError(self.failure))

    async def start(self):
        self.directory = Path(tempfile.mkdtemp(prefix='speech-native-'))
        env = os.environ.copy()
        # Qwen and CosyVoice may use different Edge-LLM plugin builds.
        cfg = json.loads(self.config.read_text())
        plugin = Path(os.environ.get('COSYVOICE_PLUGIN_PATH', cfg['plugin']))
        env['EDGELLM_PLUGIN_PATH'] = str(plugin if plugin.is_absolute() else self.root / plugin)
        model = Path(os.environ.get('COSYVOICE_MODEL_DIR', PROJECT / 'models/cosyvoice')).expanduser().resolve()
        env['COSYVOICE_MODEL_DIR'] = str(model)
        # Validate the same absolute paths passed to the native workers, not
        # the Qwen plugin inherited by the parent Python process.
        files = {key: model / value for key, value in cfg['files'].items()}
        files['plugin'] = Path(env['EDGELLM_PLUGIN_PATH'])
        files.update({worker: self.root / 'build/bin' / exe
                      for worker, exe in (('llm', 'duplex'), ('acoustic', 'acoustic'))})
        for key, path in files.items():
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f'{key}: {path}')
        for worker, exe, args in (
            ('acoustic', 'acoustic', [str(self.directory / 'warmup'), str(self.config), str(self.root.parent)]),
            ('llm', 'duplex', [str(self.config), str(self.root.parent)]),
        ):
            with (self.directory / f'{worker}.log').open('wb') as stderr:
                self.procs[worker] = await asyncio.create_subprocess_exec(
                    str(self.root / 'build/bin' / exe), *args, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=stderr, env=env, limit=262144)
            self.tasks.append(asyncio.create_task(self.pump(worker)))
        await asyncio.gather(*(self.ack(w, 'global_ready', 0) for w in self.procs))

    async def begin(self):
        if self.current is not None:
            raise RuntimeError('Only one active utterance is supported')
        self.generation += 1
        g = self.generation
        directory = self.directory / f'utterance-{g}'
        directory.mkdir()
        self.current = {'g': g, 'directory': directory, 'audio': asyncio.Queue(8),
                        'error': asyncio.get_running_loop().create_future(), 'stopping': False}
        self.credit.set()
        await asyncio.gather(*(self.command(w, {'op': 'session_start', 'generation': g,
                                               'directory': str(directory)}) for w in self.procs))
        states = await asyncio.gather(*(self.ack(w, 'ready', g) for w in self.procs))
        for worker, state in zip(self.procs, states):
            if state['engine_loads'] != self.health[worker]['engine_loads']:
                raise RuntimeError('Unexpected engine reload')
        return self.current

    async def end(self):
        if not self.current:
            return
        r = self.current
        r['stopping'] = True
        try:
            await asyncio.gather(*(self.command(w, {'op': 'cancel', 'generation': r['g']}) for w in self.procs))
            await asyncio.gather(*(self.ack(w, 'cancelled', r['g']) for w in self.procs))
        except Exception as exc:
            self.failure = str(exc)
            raise
        finally:
            for key in list(self.waiters):
                if key[2] == r['g']:
                    f = self.waiters.pop(key)
                    if f.done() and not f.cancelled():
                        f.exception()
                    else:
                        f.cancel()
            shutil.rmtree(r['directory'])
            self.current = None

    async def close(self):
        # Only stop children created by this instance.
        for p in self.procs.values():
            if p.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    p.terminate()
        for p in self.procs.values():
            try:
                await asyncio.wait_for(p.wait(), 5)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    p.kill()
                await p.wait()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for f in self.waiters.values():
            if f.done() and not f.cancelled():
                f.exception()
            else:
                f.cancel()
        if self.directory:
            shutil.rmtree(self.directory)


class SpeechSystem:
    """Keep both models resident. Callbacks receive text deltas and raw PCM chunks.

    Callbacks run on the event loop and should be short, or async with backpressure.
    One request at a time. Cancellation closes Qwen's generator and resets both TTS
    owners before admission of another request.
    """

    def __init__(self, model, tts):
        self.model, self.tts = model, tts
        self.lock = asyncio.Lock()

    async def speak(self, text, *, on_text=None, on_audio=None, max_new_tokens=256, timeout=180):
        async with self.lock:
            return await asyncio.wait_for(self._speak(text, on_text, on_audio, max_new_tokens), timeout)

    async def _speak(self, text, on_text, on_audio, max_new_tokens):
        start = time.perf_counter()
        stats = {'text': '', 'samples': 0, 'chunks': 0}
        stop = threading.Event()
        chunks = queue.Queue(32)
        worker = None
        tasks = []

        async def callback(fn, value):
            if fn:
                result = fn(value)
                if hasattr(result, '__await__'):
                    await result

        def put(item):
            while not stop.is_set():
                try:
                    chunks.put(item, timeout=.05)
                    return
                except queue.Full:
                    pass

        def produce():
            stream = self.model.stream_generate(text, max_new_tokens=max_new_tokens, cancel_event=stop)
            try:
                for chunk in stream:
                    put(chunk)
                    if stop.is_set():
                        break
            except BaseException as exc:
                put(exc)
            finally:
                stream.close()
                put(None)

        try:
            r = await self.tts.begin()
            stats['tts_ready_ms'] = (time.perf_counter() - start) * 1000
            generation_start = time.perf_counter()
            worker = threading.Thread(target=produce, name='speech-qwen')
            worker.start()

            async def send_text():
                units = 0
                while True:
                    try:
                        chunk = chunks.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(.001)
                        continue
                    if isinstance(chunk, BaseException):
                        raise chunk
                    if chunk is None:
                        raise RuntimeError('Qwen stream ended without terminal chunk')
                    delta = chunk.text
                    if delta:
                        stats.setdefault('first_text_ms', (time.perf_counter() - start) * 1000)
                        units += len(delta)
                        if units > 4096:
                            raise ValueError('CosyVoice text capacity exceeded (4096 characters)')
                        if any(ord(c) < 32 and c not in '\n\t\r' for c in delta):
                            raise ValueError('Control character in generated text')
                        stats['text'] += delta
                        for offset in range(0, len(delta), 2048):
                            await self.tts.command('llm', {'op': 'text_delta', 'generation': r['g'], 'text': delta[offset:offset+2048]})
                        await callback(on_text, delta)
                    if chunk.finished:
                        reason = chunk.reason.name
                        stats['finish_reason'] = reason
                        stats['llm_ms'] = (time.perf_counter() - generation_start) * 1000
                        if reason != 'END_ID':
                            raise RuntimeError(f'Qwen output incomplete: {reason}; partial audio may already have been delivered')
                        if not units:
                            raise RuntimeError('Qwen returned empty text')
                        await self.tts.command('llm', {'op': 'text_end', 'generation': r['g']})
                        return

            async def receive_audio():
                while True:
                    event = await r['audio'].get()
                    try:
                        if event['index'] != stats['chunks'] or event['sample_start'] != stats['samples']:
                            raise RuntimeError('PCM sequence mismatch')
                        path = r['directory'] / f"chunk_{event['index']}.wav"
                        with wave.open(str(path), 'rb') as wav:
                            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (1, 2, 24000, event['samples']):
                                raise RuntimeError('PCM format mismatch')
                            pcm = wav.readframes(event['samples'])
                        if len(pcm) != event['samples'] * 2:
                            raise RuntimeError('Truncated PCM chunk')
                        stats.setdefault('first_audio_ms', (time.perf_counter() - start) * 1000)
                        await callback(on_audio, pcm)
                        stats['samples'] += event['samples']
                        stats['chunks'] += 1
                        path.unlink()
                        path.with_suffix('.f32').unlink()
                    finally:
                        r['audio'].task_done()

            async def complete():
                summary = await self.tts.ack('acoustic', 'done', r['g'])
                await r['audio'].join()
                if stats['samples'] != summary['samples'] or stats['samples'] != summary['generated_tokens'] * 960:
                    raise RuntimeError('Final sample/token mismatch')
                return summary

            async def watch_error():
                raise await r['error']

            sender = asyncio.create_task(send_text())
            receiver = asyncio.create_task(receive_audio())
            done = asyncio.create_task(complete())
            error = asyncio.create_task(watch_error())
            tasks = [sender, receiver, done, error]
            pending = set(tasks)
            while True:
                finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in finished:
                    task.result()
                if sender.done() and done.done():
                    break
            stats['total_ms'] = (time.perf_counter() - start) * 1000
            stats['complete'] = True
            return stats
        finally:
            stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if worker:
                await asyncio.to_thread(worker.join)
            await self.tts.end()


async def main(args):
    module = load_module('speech_edge_llm', QWEN / 'edge_llm.py')
    model = None
    tts = NativeTTS(timeout=args.timeout)
    try:
        model = await asyncio.to_thread(module.EdgeLLM,
            model_dir=MODEL,
            persona_path=QWEN / 'persona.md')
        await tts.start()
        print('模型已常驻加载（无 WebSocket），音频格式：24 kHz / mono / PCM s16le。', file=sys.stderr)
        system = SpeechSystem(model, tts)
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        while True:
            text = args.text if args.text is not None else await asyncio.to_thread(input, '\n输入文本（/quit 退出）：')
            if text.strip() == '/quit':
                break
            if not text.strip():
                if args.text is not None:
                    raise ValueError('Input text is empty')
                continue
            # Exclusive creation: never overwrite earlier audio.
            path = output / f'response-{time.time_ns()}.wav'
            with path.open('xb') as handle, wave.open(handle, 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24000)
                def show(delta):
                    print(delta, end='', flush=True)
                try:
                    stats = await system.speak(text, on_text=show, on_audio=wav.writeframesraw,
                                               max_new_tokens=args.max_new_tokens, timeout=args.timeout)
                except Exception:
                    print(f'\n请求失败，可能存在不完整音频：{path}', file=sys.stderr)
                    raise
            print('\n' + json.dumps({**stats, 'wav': str(path)}, ensure_ascii=False), file=sys.stderr)
            if args.text is not None:
                break
    finally:
        await tts.close()
        if model:
            await asyncio.to_thread(model.close)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text', help='Single request; omit for persistent interactive mode')
    parser.add_argument('--output-dir', default=str(BASE / 'outputs'))
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    try:
        asyncio.run(main(args))
    except (KeyboardInterrupt, EOFError):
        pass
