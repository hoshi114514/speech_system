"""Integration with the official SenseVoice Python entrypoint; no custom native bridge."""
import asyncio
import array
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import wave

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent


class NativeASR:
    """System-side configuration only; inference is owned by edge_asr.StreamingASR."""
    def __init__(self, *, engine=None, frontend=None, silence_ms=600):
        root = Path(os.environ.get("SENSEVOICE_ROOT", PROJECT / "sensevoice")).expanduser().resolve()
        model = Path(os.environ.get("SENSEVOICE_MODEL_DIR", PROJECT / "models/sensevoice")).expanduser().resolve()
        spec = importlib.util.spec_from_file_location("speech_edge_asr", root / "edge_asr.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.runtime = module.StreamingASR(
            engine=engine or os.environ.get("SENSEVOICE_ENGINE", model / "engines/ffn_awq_bf16_fsmnfp32.engine"),
            frontend=frontend or os.environ.get("SENSEVOICE_FRONTEND", model / "assets/frontend.json"),
            plugin=os.environ.get("SENSEVOICE_PLUGIN", os.environ.get("SENSEVOICE_PLUGIN_PATH", root / "build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so")),
            binding_dir=os.environ.get("SENSEVOICE_BINDING_DIR", root / "build/python"),
            partial=False, event_driven=True, silence_ms=silence_ms)

    def start_task(self, task_id):
        if not callable(getattr(self.runtime, 'start_task', None)):
            raise RuntimeError('SenseVoice runtime lacks start_task/reset; update and rebuild its Python binding')
        self.runtime.start_task(task_id)

    def reset(self, task_id=None):
        return self.runtime.reset(task_id)

    cancel_task = reset

    def accept(self, pcm, task_id=None):
        if not isinstance(pcm, bytes) or len(pcm) % 2:
            raise ValueError("PCM must be bytes containing whole PCM16LE samples")
        return self.runtime.accept_pcm16(pcm, task_id=task_id)

    def recognize_snapshot(self, task_id):
        return self.runtime.recognize_snapshot(task_id=task_id)

    def get_snapshot(self, task_id):
        """Return the latest snapshot only when this task has not changed."""
        return self.runtime.recognize_snapshot(task_id=task_id)

    def reset(self, task_id):
        return self.runtime.reset(task_id)

    def finish(self, task_id=None):
        return self.runtime.finish() if task_id is None else self.runtime.finish(task_id=task_id)

    def close(self):
        self.runtime.close()


def wav_chunks(path, chunk_samples=1600):
    with wave.open(str(path), 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, 'NONE'):
            raise ValueError('ASR WAV must be uncompressed PCM16 mono 16000 Hz')
        while pcm := wav.readframes(chunk_samples):
            yield pcm


async def asr_texts(asr, chunks, debug_timing=False):
    """Consume async PCM chunks. Emit each final segment once; EOS flushes once."""
    started = time.perf_counter()
    # The caller owns source cleanup (notably the microphone stream).
    async for pcm in chunks:
        began = time.perf_counter()
        results = await asyncio.to_thread(asr.accept, pcm)
        for result in results:
            if debug_timing:
                print('[timing] ' + json.dumps({'stage': 'asr_final' if result['is_final'] else 'asr_partial',
                      'since_asr_start_ms': (time.perf_counter() - started) * 1000,
                      'accept_ms': (time.perf_counter() - began) * 1000, **result}, ensure_ascii=False), file=sys.stderr)
            if result['is_final'] and result['text'].strip():
                yield result['text']
    for result in await asyncio.to_thread(asr.finish):
        if debug_timing:
            print('[timing] ' + json.dumps({'stage': 'asr_eos_final', **result}, ensure_ascii=False), file=sys.stderr)
        if result['is_final'] and result['text'].strip():
            yield result['text']


async def wav_source(path, chunk_samples=1600):
    """Decode any ffmpeg-supported input to the ASR contract before chunking."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    process = await asyncio.create_subprocess_exec(
        'ffmpeg', '-nostdin', '-v', 'error', '-i', str(path),
        '-f', 's16le', '-acodec', 'pcm_s16le', '-ac', '1', '-ar', '16000',
        'pipe:1', stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        while pcm := await process.stdout.read(chunk_samples * 2):
            yield pcm
        stderr = await process.stderr.read()
        code = await process.wait()
        if code:
            detail = stderr.decode('utf-8', errors='replace').strip()
            raise RuntimeError(f'ffmpeg could not normalize audio {path} (exit {code}): {detail}')
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def microphone_source(device=None):
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError('Microphone mode needs sounddevice + PortAudio; WAV mode does not') from exc
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue(maxsize=250)
    failed = loop.create_future()
    dropped = 0
    def deliver(pcm, status):
        nonlocal dropped
        if failed.done():
            return
        if status:
            failed.set_result(RuntimeError(f'Microphone device status: {status}; stopping rather than dropping PCM'))
        elif queue.full():
            dropped += 1
            failed.set_result(RuntimeError(f'Microphone consumer fell behind ({dropped} blocks); stopping rather than dropping PCM'))
        else:
            queue.put_nowait(pcm)
    def callback(indata, frames, time_info, status):
        loop.call_soon_threadsafe(deliver, bytes(indata), str(status) if status else '')
    with sd.RawInputStream(samplerate=16000, channels=1, dtype='int16',
                           blocksize=1600, device=device, callback=callback):
        while True:
            get = asyncio.create_task(queue.get())
            try:
                done, _ = await asyncio.wait([get, failed], return_when=asyncio.FIRST_COMPLETED)
                if failed in done:
                    raise failed.result()
                pcm = get.result()
                if sys.byteorder != 'little':
                    samples = array.array('h'); samples.frombytes(pcm); samples.byteswap(); pcm = samples.tobytes()
                yield pcm
            finally:
                get.cancel()
                await asyncio.gather(get, return_exceptions=True)
