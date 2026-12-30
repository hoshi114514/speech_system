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
import subprocess
import sys
import tempfile
import threading
import time
import wave

from playback import audio_sink

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent
QWEN = Path(os.environ.get('QWEN_ROOT', PROJECT / 'qwen')).expanduser().resolve()
MODEL = Path(os.environ.get('EDGELLM_MODEL_DIR', PROJECT / 'models/qwen/llm')).expanduser().resolve()
COSY = Path(os.environ.get('COSYVOICE_ROOT', PROJECT / 'cosyvoice')).expanduser().resolve()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


class MemoryDebug:
    """Optional global CUDA/RAM snapshots; no Torch dependency."""

    def __init__(self, enabled=False, log_path=None, interval_ms=100):
        self.enabled = enabled or log_path is not None
        self.previous = None
        self.phase = 'startup'
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.started = time.perf_counter()
        self.minimum = None
        self.samples = 0
        self.cuda_lib = None
        self.interval = interval_ms / 1000
        self.log = None
        if log_path is not None:
            path = Path(log_path).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open('x', encoding='utf-8')
            print(f'[memory] Background memory log: {path}', file=sys.stderr, flush=True)
            self.thread = threading.Thread(target=self._sample_loop, name='memory-sampler', daemon=True)
            self.thread.start()

    def _sample_loop(self):
        while not self.stop_event.is_set():
            self.snapshot(None)
            self.stop_event.wait(self.interval)

    def snapshot(self, stage):
        if not self.enabled:
            return
        with self.lock:
            if stage is not None:
                self.phase = stage
            self._snapshot(stage)

    def _snapshot(self, stage):
        import ctypes
        import ctypes.util
        row = {'stage': self.phase, 'kind': 'sample' if stage is None else 'event',
               'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               'elapsed_ms': round((time.perf_counter() - self.started) * 1000, 2),
               'pid': os.getpid()}
        try:
            if self.cuda_lib is None:
                self.cuda_lib = ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.12')
            fn = self.cuda_lib.cudaMemGetInfo
            fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            fn.restype = ctypes.c_int
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            code = fn(ctypes.byref(free), ctypes.byref(total))
            if code:
                row['cuda_error_code'] = code
            else:
                used = total.value - free.value
                row.update(cuda_total_MiB=round(total.value / 2**20, 1),
                           cuda_used_MiB=round(used / 2**20, 1),
                           cuda_free_MiB=round(free.value / 2**20, 1))
                if self.previous is not None:
                    row['cuda_used_delta_MiB'] = round((used - self.previous) / 2**20, 1)
                self.previous = used
        except Exception as exc:
            row['cuda_query_error'] = str(exc)
        try:
            fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
            for key in ('MemTotal', 'MemFree', 'MemAvailable', 'Cached', 'Shmem', 'CmaFree', 'SwapTotal', 'SwapFree'):
                if key in fields:
                    row[key + '_MiB'] = round(int(fields[key].split()[0]) / 1024, 1)
        except Exception as exc:
            row['ram_query_error'] = str(exc)
        self.samples += 1
        if 'cuda_free_MiB' in row and (self.minimum is None or row['cuda_free_MiB'] < self.minimum['cuda_free_MiB']):
            self.minimum = row.copy()
        stream = self.log if self.log is not None else sys.stderr
        print('[memory] ' + json.dumps(row, ensure_ascii=False), file=stream, flush=True)

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        if self.log is not None:
            with self.lock:
                print('[memory-summary] ' + json.dumps({'samples': self.samples,
                      'interval_ms': self.interval * 1000, 'minimum_cuda_free': self.minimum},
                      ensure_ascii=False), file=self.log, flush=True)
                self.log.close()
                self.log = None


class NativeTTS:
    """Retain the existing C++ CUDA owners; communicate over anonymous pipes."""

    def __init__(self, root=COSY, config=None, timeout=180, memory_debug=None, reclaim_caches=False):
        self.reclaim_caches = reclaim_caches
        self.memory_debug = memory_debug or MemoryDebug()
        self.root = Path(root).resolve()
        self.config = Path(config or os.environ.get('COSYVOICE_CONFIG', self.root / 'config/runtime.json')).resolve()
        self.timeout = timeout
        # Optional compiled-runtime root; Python/native protocol stays from this checkout.
        self.runtime_root = Path(os.environ.get('COSYVOICE_RUNTIME_ROOT', self.root)).expanduser().resolve()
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

    def stderr_tail(self, worker):
        """Capture native diagnostics before close() removes temporary files."""
        if self.directory is None:
            return '(native log unavailable)'
        try:
            with (self.directory / f'{worker}.log').open('rb') as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(0, handle.tell() - 16384))
                return handle.read().decode('utf-8', errors='replace').strip() or '(empty native stderr)'
        except OSError as exc:
            return f'(cannot read native stderr: {exc})'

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
                elif worker == 'llm' and kind == 'llm_chunk_timing':
                    wall_time = time.time()
                    timed = {**event, 'wall_time': wall_time,
                             'wall_clock': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(wall_time)) +
                             f'.{int((wall_time % 1) * 1000):03d}'}
                    request.setdefault('cosyvoice_llm_timings', []).append(timed)
                    print('[cosyvoice-timing] ' + json.dumps(timed, ensure_ascii=False),
                          file=sys.stderr, flush=True)
                elif worker == 'llm' and kind == 'speech_token':
                    request.setdefault('first_speech_token_at', time.perf_counter())
                    await self.command('acoustic', {'op': 'tokens', 'generation': g, 'tokens': [event['id']]})
                elif worker == 'llm' and kind == 'done':
                    await self.command('acoustic', {'op': 'text_end', 'generation': g})
                elif worker == 'acoustic' and kind == 'first_chunk_started':
                    request.setdefault('first_acoustic_chunk_started_at', time.perf_counter())
                    request['first_acoustic_chunk_event'] = event
                elif kind == 'pcm_chunk':
                    await asyncio.wait_for(request['audio'].put(event), self.timeout)
            code = await p.wait()
            raise RuntimeError(f'{worker} exited with code {code}\n'
                               f'--- {worker} native stderr (last 16 KiB) ---\n'
                               f'{self.stderr_tail(worker)}\n--- end native stderr ---')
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
        configured = os.environ.get('COSYVOICE_MODEL_DIR', cfg.get('model_dir', ''))
        model = Path(configured).expanduser() if configured else self.root.parent / 'models/cosyvoice'
        if not model.is_absolute():
            model = self.config.parent / model
        model = model.resolve()
        plugin = Path(os.environ.get('COSYVOICE_PLUGIN_PATH', cfg['plugin'])).expanduser()
        if not plugin.is_absolute():
            plugin = self.runtime_root / plugin
        plugin = plugin.resolve()
        env['COSYVOICE_MODEL_DIR'] = str(model)
        # NativeConfig reads the plugin from JSON, not COSYVOICE_PLUGIN_PATH.
        # Use a private config; never rewrite the bundle's deployment config.
        cfg['model_dir'], cfg['plugin'] = str(model), str(plugin)
        native_config = self.directory / 'runtime.json'
        native_config.write_text(json.dumps(cfg, ensure_ascii=False))
        files = {key: str(model / value) for key, value in cfg['files'].items()}
        files['plugin'] = str(plugin)
        for key, path in files.items():
            if not Path(path).is_file() or Path(path).stat().st_size == 0:
                raise FileNotFoundError(f'{key}: {path}')
        # Keep the component's engine/resource/plugin and build hash validation.
        artifacts = load_module('speech_cosy_artifacts', self.root / 'tools/artifacts.py')
        artifacts.ROOT = self.runtime_root
        artifacts.verify_model(model, files)
        env['EDGELLM_PLUGIN_PATH'] = str(plugin)
        libraries = [str(self.runtime_root / 'build/lib')]
        if os.environ.get('TRT_LIB_DIR'):
            libraries.append(os.environ['TRT_LIB_DIR'])
        libraries.append(str(Path(os.environ.get('CUDA_HOME', '/usr/local/cuda')) / 'lib64'))
        env['LD_LIBRARY_PATH'] = ':'.join(libraries + [env.get('LD_LIBRARY_PATH', '')])
        for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            env[variable] = '4'
        for worker, exe, args in (
            ('acoustic', 'acoustic', [str(self.directory / 'warmup'), str(native_config), str(self.root)]),
            ('llm', 'duplex', [str(native_config), str(self.root)]),
        ):
            executable = self.runtime_root / 'build/bin' / exe
            self.memory_debug.snapshot(f'before cosyvoice {worker} start')
            if not executable.is_file():
                raise FileNotFoundError(f'{worker}: {executable}')
            with (self.directory / f'{worker}.log').open('wb') as stderr:
                self.procs[worker] = await asyncio.create_subprocess_exec(
                    str(executable), *args, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=stderr, env=env, limit=262144)
            self.tasks.append(asyncio.create_task(self.pump(worker)))
            if self.memory_debug.enabled or self.reclaim_caches:
                await self.ack(worker, 'global_ready', 0)
                self.memory_debug.snapshot(f'after cosyvoice {worker} ready (load + warmup)')
                if self.reclaim_caches:
                    await asyncio.to_thread(drop_file_caches)
                    self.memory_debug.snapshot(f'after cosyvoice {worker} file cache reclaim')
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
            for key in ('pid', 'engine_loads', 'context_creates'):
                if state[key] != self.health[worker][key]:
                    raise RuntimeError(f'Unexpected {worker} {key} change')
        self.current['workers'] = {w: {k: state[k] for k in ('pid', 'engine_loads', 'context_creates')}
                                   for w, state in zip(self.procs, states)}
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

    def __init__(self, model, tts, debug_timing=False, memory_debug=None, debug_qwen_tokens=False):
        self.model, self.tts = model, tts
        self.debug_qwen_tokens = debug_qwen_tokens
        self.memory_debug = memory_debug
        self.debug_timing = debug_timing
        self.lock = asyncio.Lock()

    async def speak(self, text, *, on_text=None, on_audio=None, max_new_tokens=256, timeout=180):
        async with self.lock:
            return await asyncio.wait_for(self._speak(text, on_text, on_audio, max_new_tokens), timeout)

    async def speak_verified(self, key, drafts, *, on_text=None, on_audio=None, timeout=180):
        """Final authorized native resume deltas go straight to TTS."""
        async with self.lock:
            # Barrier follows all already-authorized intermediate work. Missing
            # candidates fail closed before a TTS session is opened.
            matches = await asyncio.get_running_loop().run_in_executor(drafts.pool, drafts.require_candidate, key)
            if not matches:
                return {'complete': False, 'release_skipped': True, 'reason': 'prepared_mismatch'}
            prefix = None
            if callable(getattr(drafts, 'prefix', None)):
                prefix = await asyncio.get_running_loop().run_in_executor(
                    drafts.pool, drafts.prefix, key, drafts.prepare_tokens)
            return await asyncio.wait_for(self._speak(None, on_text, on_audio, 256,
                stream_factory=lambda stop: drafts.resume(key, stop), executor=drafts.pool,
                prefix_text=None if prefix is None else prefix.text), timeout)

    async def _speak(self, text, on_text, on_audio, max_new_tokens,
                     stream_factory=None, executor=None, prefix_text=None):
        start = time.perf_counter()
        stats = {'text': '', 'samples': 0, 'chunks': 0}
        def timing(stage, **values):
            wall_time = time.time()
            wall_clock = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(wall_time)) + \
                f'.{int((wall_time % 1) * 1000):03d}'
            if self.memory_debug is not None and stage != 'pcm_chunk_ready':
                self.memory_debug.snapshot(stage)
            if self.debug_timing:
                print('\n[timing] ' + json.dumps({'stage': stage,
                      'wall_time': wall_time, 'wall_clock': wall_clock,
                      'since_request_ms': round((time.perf_counter() - start) * 1000, 2),
                      **values}, ensure_ascii=False), file=sys.stderr, flush=True)
        timing('request_start')
        stop = threading.Event()
        prefix_sent = threading.Event()
        first_pcm_ready = threading.Event()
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
            stream = None
            try:
                if prefix_text:
                    prefix_sent.wait(30)
                    if not prefix_sent.is_set():
                        raise TimeoutError('CosyVoice did not accept prepared prefix')
                    first_pcm_ready.wait(30)
                    if not first_pcm_ready.is_set():
                        raise TimeoutError('CosyVoice produced no first PCM packet')
                stream = (stream_factory(stop) if stream_factory is not None else
                          self.model.stream_generate(text, max_new_tokens=max_new_tokens, cancel_event=stop))
                for chunk in stream:
                    if chunk.text:
                        stats.setdefault('qwen_first_delta_ms', (time.perf_counter() - start) * 1000)
                    stats['qwen_output_tokens'] = stats.get('qwen_output_tokens', 0) + len(getattr(chunk, 'token_ids', ()))
                    if self.debug_qwen_tokens and getattr(chunk, 'token_ids', None):
                        print('[qwen-token] ' + json.dumps({'ids': list(chunk.token_ids), 'text': chunk.text,
                              'finished': chunk.finished, 'reason': getattr(getattr(chunk, 'reason', None), 'name', None)}, ensure_ascii=False),
                              file=sys.stderr, flush=True)
                    if chunk.finished:
                        stats['qwen_finished_ms'] = (time.perf_counter() - start) * 1000
                    put(chunk)
                    if stop.is_set():
                        break
            except BaseException as exc:
                put(exc)
            finally:
                try:
                    if stream is not None:
                        stream.close()
                finally:
                    put(None)

        try:
            r = await self.tts.begin()
            stats['workers'] = r['workers']
            stats['tts_ready_ms'] = (time.perf_counter() - start) * 1000
            timing('tts_session_ready')
            generation_start = time.perf_counter()
            if executor is not None:
                worker = executor.submit(produce)
            else:
                worker = threading.Thread(target=produce, name='speech-qwen')
                worker.start()

            async def send_text():
                units = 0
                if prefix_text:
                    await self.tts.command('llm', {'op': 'text_delta', 'generation': r['g'], 'text': prefix_text})
                    stats['text'] += prefix_text
                    units += len(prefix_text)
                    stats['first_text_ms'] = (time.perf_counter() - start) * 1000
                    prefix_sent.set()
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
                        if 'first_text_ms' not in stats:
                            stats['first_text_ms'] = (time.perf_counter() - start) * 1000
                            timing('first_qwen_text')
                        units += len(delta)
                        if units > 4096:
                            raise ValueError('CosyVoice text capacity exceeded (4096 characters)')
                        if any(ord(c) < 32 and c not in '\n\t\r' for c in delta):
                            raise ValueError('Control character in generated text')
                        stats['text'] += delta
                        for offset in range(0, len(delta), 2048):
                            await self.tts.command('llm', {'op': 'text_delta', 'generation': r['g'], 'text': delta[offset:offset+2048]})
                            if 'first_text_sent_ms' not in stats:
                                stats['first_text_sent_ms'] = (time.perf_counter() - start) * 1000
                                timing('first_text_written_to_tts_pipe')
                        await callback(on_text, delta)
                    if chunk.finished:
                        reason = chunk.reason.name
                        stats['finish_reason'] = reason
                        stats['llm_ms'] = (time.perf_counter() - generation_start) * 1000
                        timing('qwen_terminal_consumed', reason=reason,
                               native_stream_finished_ms=stats.get('qwen_finished_ms'))
                        if reason != 'END_ID':
                            raise RuntimeError(f'Qwen output incomplete: {reason}; partial audio may already have been delivered')
                        if not units:
                            raise RuntimeError('Qwen returned empty text')
                        if stream_factory is not None:
                            # Exhaust verification to obtain its official result /
                            # history commit before reporting successful text EOS.
                            while True:
                                try:
                                    terminal = chunks.get_nowait()
                                except queue.Empty:
                                    await asyncio.sleep(.001)
                                    continue
                                if isinstance(terminal, BaseException):
                                    raise terminal
                                if terminal is not None:
                                    raise RuntimeError('Unexpected chunk after verification terminal')
                                break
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
                        now_ms = (time.perf_counter() - start) * 1000
                        stats.setdefault('first_audio_ms', now_ms)
                        gap_ms = now_ms - stats.get('last_audio_ms', now_ms)
                        stats['last_audio_ms'] = now_ms
                        timing('pcm_chunk_ready', index=event['index'], samples=event['samples'],
                               audio_ms=event['samples'] / 24, gap_ms=round(gap_ms, 2),
                               native_elapsed_ms=event.get('elapsed_ms'),
                               native_flow_ms=event.get('flow_ms'),
                               native_hifi_ms=event.get('hifi_ms'),
                               native_estimator_calls=event.get('estimator_calls'),
                               native_encoder_calls=event.get('encoder_calls'),
                               native_token_start=event.get('token_start'),
                               native_new_tokens=event.get('new_tokens'),
                               native_lookahead=event.get('lookahead'),
                               native_duration_seconds=event.get('duration_seconds'),
                               native_file_write_included=event.get('pcm_includes_file_write'))
                        if 'first_speech_token_at' in r and 'first_speech_token_ms' not in stats:
                            stats['first_speech_token_ms'] = (r['first_speech_token_at'] - start) * 1000
                            timing('first_tts_speech_token_observed',
                                   event_since_request_ms=stats['first_speech_token_ms'])
                        first_pcm_ready.set()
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
            stats['audio_before_qwen_finished'] = stats.get('first_audio_ms', float('inf')) < stats['qwen_finished_ms']
            stats['audio_seconds'] = stats['samples'] / 24000
            stats['rtf_e2e'] = stats['total_ms'] / 1000 / stats['audio_seconds'] if stats['audio_seconds'] else None
            if 'first_acoustic_chunk_started_at' in r:
                stats['first_acoustic_chunk_started_ms'] = (r['first_acoustic_chunk_started_at'] - start) * 1000
                stats['first_acoustic_chunk_event'] = r.get('first_acoustic_chunk_event')
            stats['cosyvoice_llm_timings'] = r.get('cosyvoice_llm_timings', [])
            stats['qwen_generation_ms'] = stats['qwen_finished_ms'] - stats['tts_ready_ms']
            stats['qwen_tokens_per_second'] = stats['qwen_output_tokens'] * 1000 / stats['qwen_generation_ms'] if stats['qwen_generation_ms'] > 0 else None
            stats['text_to_first_pcm_ms'] = stats['first_audio_ms'] - stats['first_text_ms']
            if 'first_speech_token_at' in r:
                stats['first_speech_token_ms'] = (r['first_speech_token_at'] - start) * 1000
                stats['speech_token_to_first_pcm_ms'] = stats['first_audio_ms'] - stats['first_speech_token_ms']
            timing('request_complete', metrics=stats)
            stats['complete'] = True
            return stats
        finally:
            stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if worker:
                if executor is not None:
                    await asyncio.shield(asyncio.wrap_future(worker))
                else:
                    await asyncio.to_thread(worker.join)
            await self.tts.end()


def drop_file_caches():
    """Explicit opt-in, system-wide page-cache reclaim; never run the model as root."""
    print('[cache] Syncing and dropping reclaimable file pages (drop_caches=1).',
          file=sys.stderr, flush=True)
    os.sync()
    if os.geteuid() == 0:
        Path('/proc/sys/vm/drop_caches').write_text('1\n')
    else:
        result = subprocess.run(
            ['sudo', '-n', 'tee', '/proc/sys/vm/drop_caches'],
            input='1\n', text=True, capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError('Cannot drop file caches. Run sudo -v before launching, '
                               'then use --drop-caches-after-qwen again. '
                               + result.stderr.strip())
    print('[cache] File-page cache reclaim completed.', file=sys.stderr, flush=True)


@contextlib.asynccontextmanager
async def reply_audio(path, device):
    with path.open('xb') as handle, wave.open(handle, 'wb') as wav:
        wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
        async with audio_sink(wav, device) as write_audio:
            yield write_audio


async def main(args):
    module = load_module('speech_edge_llm', QWEN / 'edge_llm.py')
    model = None
    asr = None
    audio_inputs = None
    source = None
    memory = MemoryDebug(args.debug_memory, args.memory_log, args.memory_interval_ms)
    tts = NativeTTS(timeout=args.timeout, memory_debug=memory,
                    reclaim_caches=args.drop_caches_after_qwen)
    try:
        startup_at = time.perf_counter()
        memory.snapshot('before qwen load')
        model = await asyncio.to_thread(module.EdgeLLM,
            model_dir=MODEL,
            persona_path=QWEN / 'persona.md')
        qwen_loaded_at = time.perf_counter()
        memory.snapshot('after qwen load (includes CUDA graph capture)')
        if args.drop_caches_after_qwen:
            await asyncio.to_thread(drop_file_caches)
            memory.snapshot('after post-qwen file cache reclaim')
        tts_load_at = time.perf_counter()
        await tts.start()
        if args.debug_timing:
            print('[timing] ' + json.dumps({'stage': 'startup_complete',
                  'qwen_load_ms': (qwen_loaded_at - startup_at) * 1000,
                  'cache_reclaim_and_gap_ms': (tts_load_at - qwen_loaded_at) * 1000,
                  'tts_load_and_warmup_ms': (time.perf_counter() - tts_load_at) * 1000}),
                  file=sys.stderr, flush=True)
        memory.snapshot('all models ready')
        if args.asr_wav or args.microphone:
            from asr import NativeASR, asr_texts, wav_source, microphone_source
            began = time.perf_counter()
            asr = await asyncio.to_thread(NativeASR, silence_ms=args.asr_silence_ms)
            memory.snapshot('after sensevoice load')
            if args.drop_caches_after_qwen:
                await asyncio.to_thread(drop_file_caches)
                memory.snapshot('after sensevoice file cache reclaim')
            if args.debug_timing:
                print('[timing] ' + json.dumps({'stage': 'asr_loaded', 'load_ms': (time.perf_counter()-began)*1000}), file=sys.stderr)
            source = wav_source(args.asr_wav) if args.asr_wav else microphone_source(args.input_device)
            audio_inputs = asr_texts(asr, source, args.debug_timing)
        print('模型已常驻加载（无 WebSocket），音频格式：24 kHz / mono / PCM s16le。', file=sys.stderr)
        system = SpeechSystem(model, tts, debug_timing=args.debug_timing, memory_debug=memory,
                              debug_qwen_tokens=args.debug_qwen_tokens)
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        if args.frontend:
            from frontend_gate import Drafts, Gate, native_frontend, run_frontend
            memory.snapshot('before frontend VAD/TurnSense load')
            vad, turn = await asyncio.to_thread(native_frontend, args.frontend_models, args.frontend_binding_dir)
            memory.snapshot('after frontend VAD/TurnSense load')
            if args.drop_caches_after_qwen:
                await asyncio.to_thread(drop_file_caches)
                memory.snapshot('after frontend file cache reclaim')
            def frontend_event(event):
                wall_time = time.time()
                event = {**event, 'wall_time': wall_time,
                         'wall_clock': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(wall_time)) +
                         f'.{int((wall_time % 1) * 1000):03d}'}
                print('[frontend] ' + json.dumps(event, ensure_ascii=False), file=sys.stderr, flush=True)
            drafts = Drafts(model, on_event=frontend_event,
                            prepare_tokens=args.frontend_prepare_tokens)
            gate = Gate(vad, turn, asr, drafts, silence_ms=args.frontend_silence_ms,
                        on_event=frontend_event)
            async def respond(key):
                path = output / f'response-{time.time_ns()}.wav'
                async with reply_audio(path, getattr(args, "output_device", 'default')) as write_audio:
                    stats = await system.speak_verified(key, drafts, on_text=lambda delta: print(delta, end='', flush=True),
                                                      on_audio=write_audio, timeout=args.timeout)
                print('\n' + json.dumps({**stats, 'wav': str(path)}, ensure_ascii=False), file=sys.stderr)
                if args.require_overlap and not stats['audio_before_qwen_finished']:
                    raise RuntimeError('No PCM arrived before final Qwen verification finished')
            await run_frontend(source, gate, respond)
            return
        request_index = 0
        while True:
            if audio_inputs is not None:
                try:
                    memory.snapshot('asr listening/recognizing; waiting for final text')
                    text = await audio_inputs.__anext__()
                except StopAsyncIteration:
                    break
                print('\n[asr final] ' + text, file=sys.stderr, flush=True)
            else:
                text = args.text if args.text is not None else await asyncio.to_thread(input, '\n输入文本（/quit 退出）：')
            if text.strip() == '/quit':
                break
            if not text.strip():
                if args.text is not None:
                    raise ValueError('Input text is empty')
                continue
            # Exclusive creation: never overwrite earlier audio.
            path = output / f'response-{time.time_ns()}.wav'
            async with reply_audio(path, getattr(args, "output_device", 'default')) as write_audio:
                def show(delta):
                    print(delta, end='', flush=True)
                try:
                    memory.snapshot(f'request {request_index + 1}: qwen + streaming tts inference')
                    stats = await system.speak(text, on_text=show, on_audio=write_audio,
                                               max_new_tokens=args.max_new_tokens, timeout=args.timeout)
                except Exception:
                    print(f'\n请求失败，可能存在不完整音频：{path}', file=sys.stderr)
                    raise
            memory.snapshot('after request completion and reset')
            stats['qwen_load_count'] = model.load_count
            stats['qwen_generation_count'] = model.generation_count
            print('\n' + json.dumps({**stats, 'wav': str(path)}, ensure_ascii=False), file=sys.stderr)
            if args.require_overlap and not stats['audio_before_qwen_finished']:
                raise RuntimeError('No PCM arrived before Qwen finished; use a longer response to verify overlap')
            request_index += 1
            if args.text is not None and request_index >= args.repeat:
                break
    except BaseException:
        memory.snapshot('failure before cleanup (failed worker may already have freed memory)')
        raise
    finally:
        try:
            if audio_inputs is not None:
                await audio_inputs.aclose()
            if source is not None:
                await source.aclose()
            if asr is not None:
                await asyncio.to_thread(asr.close)
            await tts.close()
            if model:
                await asyncio.to_thread(model.close)
            memory.snapshot('after model cleanup')
        finally:
            memory.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--text', help='Single text request; omit for interactive mode')
    inputs.add_argument('--asr-wav', help='Stream PCM16 mono 16kHz WAV through native ASR')
    inputs.add_argument('--microphone', action='store_true', help='Capture 16kHz mono microphone via sounddevice')
    parser.add_argument('--frontend', action='store_true', help='Opt in to Silero + TurnSense gated, text-only speculative Qwen')
    parser.add_argument('--frontend-models', help='Frontend assets; default FRONTEND_MODEL_DIR or models/frontend')
    parser.add_argument('--frontend-binding-dir', help='Exact native binding directory; default FRONTEND_BINDING_DIR or fromtend/build')
    parser.add_argument('--frontend-silence-ms', type=int, default=300)
    parser.add_argument('--frontend-prepare-tokens', type=int, default=15,
                        help='Number of prepared Qwen tokens released before finalization')
    parser.add_argument('--output-device', default='default',
                        help='Playback device name/index (default: system output); use none for WAV only')
    parser.add_argument('--input-device', help='sounddevice input device name')
    parser.add_argument('--asr-silence-ms', type=int, default=600)
    parser.add_argument('--output-dir', default=str(BASE / 'outputs'))
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--debug-qwen-tokens', action='store_true',
                        help='Print native Qwen token IDs alongside decoded text')
    parser.add_argument('--debug-timing', action='store_true',
                        help='Print live pipeline timing events and per-chunk arrival times')
    parser.add_argument('--drop-caches-after-qwen', '--drop-caches-after-load', action='store_true',
                        help='Sync/reclaim system-wide file cache after Qwen, each TTS worker and ASR load; requires sudo -v')
    parser.add_argument('--memory-log', help='Write continuous CUDA/RAM samples to a new log file, not terminal')
    parser.add_argument('--memory-interval-ms', type=int, default=100, help='Memory sampling interval, default 100ms')
    parser.add_argument('--debug-memory', action='store_true',
                        help='Log global CUDA/RAM memory; load TTS workers sequentially for attribution')
    parser.add_argument('--repeat', type=int, default=1, help='Repeat --text with resident models')
    parser.add_argument('--require-overlap', action='store_true', help='Fail unless PCM arrives before Qwen finishes')
    args = parser.parse_args()
    if args.frontend and not (args.asr_wav or args.microphone):
        parser.error('--frontend requires --asr-wav or --microphone')
    if args.frontend_silence_ms < 0:
        parser.error('--frontend-silence-ms must be nonnegative')
    if args.frontend_prepare_tokens < 1 or args.frontend_prepare_tokens > 100:
        parser.error('--frontend-prepare-tokens must be in [1, 100]')
    if args.memory_interval_ms < 20:
        parser.error('--memory-interval-ms must be at least 20')
    if args.repeat < 1 or (args.repeat != 1 and args.text is None):
        parser.error('--repeat must be positive and requires --text')
    try:
        asyncio.run(main(args))
    except (KeyboardInterrupt, EOFError):
        pass
