"""Compare warm CosyVoice-only, serial Qwen->TTS, and concurrent Qwen/TTS.

Run via system_test/run.sh so component paths/LD_LIBRARY_PATH are configured.
This is a real GPU benchmark helper; each mode gets a fresh TTS utterance.
"""
import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import wave

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from speech_system import NativeTTS, SpeechSystem, load_module, QWEN, MODEL


class FixedTextModel:
    """Text source adapter so SpeechSystem's real TTS streaming path can be reused."""
    def __init__(self, text):
        self.text = text

    def stream_generate(self, _prompt, **kwargs):
        yield SimpleNamespace(text=self.text, token_ids=(), finished=True,
                              reason=SimpleNamespace(name='END_ID'))


def wav_callback(path):
    handle = path.open('xb')
    wav = wave.open(handle, 'wb')
    wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
    return handle, wav


async def run_tts_only(tts, text, path, timeout):
    model = FixedTextModel(text)
    system = SpeechSystem(model, tts)
    handle, wav = wav_callback(path)
    start = time.perf_counter()
    try:
        stats = await system.speak(text, on_audio=wav.writeframesraw, timeout=timeout)
    finally:
        wav.close()
        handle.close()
    return stats, (time.perf_counter() - start) * 1000


def release_prepared_state(model, prepared):
    """Release a state-machine lease for benchmark isolation.

    The current public compatibility discard_prepared() accepts the legacy
    PreparedCandidate wrapper, while the state-machine API returns LLMState.
    Fall back to the runtime owner for the latter so the next mode does not
    retain the previous mode's active KV lease.
    """
    discard = getattr(model, 'discard_prepared', None)
    if callable(discard):
        try:
            discard(prepared)
            return
        except (TypeError, ValueError):
            pass
    runtime = getattr(model, '_runtime', None)
    if runtime is None:
        raise RuntimeError('Qwen runtime does not expose prepared-state cleanup')
    if getattr(prepared, 'lease', None) != runtime.active_lease():
        raise RuntimeError('Prepared state lease changed before benchmark cleanup')
    runtime.discard_prepared()


async def prepare_state(model, prompt, count):
    started = time.perf_counter()
    prepared = await asyncio.to_thread(
        model.prepare, prompt, max_draft_tokens=count,
        temperature=0.7, top_p=0.9, top_k=50)
    prepare_ms = (time.perf_counter() - started) * 1000
    output_started = time.perf_counter()
    prefix = await asyncio.to_thread(model.output_token, prepared, count)
    output_ms = (time.perf_counter() - output_started) * 1000
    return prepared, prefix, prepare_ms, output_ms


def drop_file_caches():
    os.sync()
    if os.geteuid() == 0:
        Path('/proc/sys/vm/drop_caches').write_text('1\n')
    else:
        import subprocess
        result = subprocess.run(['sudo', '-n', 'tee', '/proc/sys/vm/drop_caches'],
                                input='1\n', text=True, capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError('Cannot drop file caches; run sudo -v before benchmark: ' + result.stderr.strip())


async def main(args):
    module = load_module('speech_benchmark_qwen', QWEN / 'edge_llm.py')
    tts = NativeTTS(timeout=args.timeout, reclaim_caches=args.drop_caches_after_load)
    model = None
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        model = await asyncio.to_thread(module.EdgeLLM, model_dir=MODEL,
                                        persona_path=QWEN / 'persona.md', history=False)
        if args.drop_caches_after_load:
            await asyncio.to_thread(drop_file_caches)
        await tts.start()
        print('Models loaded; running warmup requests.', file=sys.stderr, flush=True)
        with tempfile.TemporaryDirectory(prefix='tts-benchmark-warmup-') as warmup_dir:
            warmup_path = Path(warmup_dir) / 'cosy.wav'
            warmup_text = await asyncio.to_thread(model.generate, args.prompt,
                                                   max_new_tokens=args.max_new_tokens,
                                                   history=False)
            await run_tts_only(tts, warmup_text, warmup_path, args.timeout)
            warmup_path = Path(warmup_dir) / 'concurrent.wav'
            handle, wav = wav_callback(warmup_path)
            try:
                await SpeechSystem(model, tts).speak(args.prompt, on_audio=wav.writeframesraw,
                                                     max_new_tokens=args.max_new_tokens, timeout=args.timeout)
            finally:
                wav.close(); handle.close()
        print('Warmup complete; running measured modes.', file=sys.stderr, flush=True)

        serial_start = time.perf_counter()
        qwen_start = time.perf_counter()
        serial_text = await asyncio.to_thread(model.generate, args.prompt,
                                               max_new_tokens=args.max_new_tokens,
                                               history=False)
        qwen_ms = (time.perf_counter() - qwen_start) * 1000
        # Use the exact same Qwen text for the CosyVoice-only and serial arms.
        path = output / f'cosyvoice-only-serial-text-{time.time_ns()}.wav'
        stats, _tts_system_ms = await run_tts_only(tts, serial_text, path, args.timeout)
        rows.append({'mode': 'cosyvoice_only', 'paired_with': 'qwen_serial_then_tts',
                     'input_text': serial_text, 'total_ms': stats['total_ms'],
                     'wav': str(path), **stats})
        path = output / f'qwen-serial-tts-{time.time_ns()}.wav'
        stats, _tts_system_ms = await run_tts_only(tts, serial_text, path, args.timeout)
        serial_total = qwen_ms + stats['total_ms']
        rows.append({'mode': 'qwen_serial_then_tts', 'prompt': args.prompt,
                     'text': serial_text, 'qwen_generate_ms': qwen_ms,
                     'tts_total_ms': stats['total_ms'], 'total_ms': serial_total,
                     'wav': str(path), **stats})

        path = output / f'qwen-concurrent-tts-{time.time_ns()}.wav'
        handle, wav = wav_callback(path)
        concurrent = SpeechSystem(model, tts, debug_timing=args.debug_timing)
        try:
            stats = await concurrent.speak(args.prompt, on_text=lambda delta: print(delta, end='', flush=True),
                                           on_audio=wav.writeframesraw,
                                           max_new_tokens=args.max_new_tokens, timeout=args.timeout)
        finally:
            wav.close()
            handle.close()
        # Re-run the exact concurrent output as TTS-only to isolate contention.
        concurrent_text = stats['text']
        paired_path = output / f'cosyvoice-only-concurrent-text-{time.time_ns()}.wav'
        paired_stats, _ = await run_tts_only(tts, concurrent_text, paired_path, args.timeout)
        rows.append({'mode': 'qwen_concurrent_with_tts', 'prompt': args.prompt,
                     'wav': str(path), 'paired_cosyvoice_only_ms': paired_stats['total_ms'],
                     'paired_cosyvoice_only_first_audio_ms': paired_stats.get('first_audio_ms'),
                     'paired_cosyvoice_only_gap_ms': paired_stats.get('last_audio_ms'), **stats})
        rows.append({'mode': 'cosyvoice_only_concurrent_text', 'input_text': concurrent_text,
                     'total_ms': paired_stats['total_ms'], 'wav': str(paired_path), **paired_stats})

        # Prefix-only: prepare a bounded Qwen prefix, send only the decoded
        # prefix text to CosyVoice, then discard the Qwen lease before measuring.
        # This isolates the effect of incomplete text from retained GPU state.
        prefix_state, prefix_chunk, prefix_prepare_ms, prefix_output_ms = await prepare_state(
            model, args.prompt, args.prepare_tokens)
        prefix_path = output / f'qwen-prefix-only-tts-{time.time_ns()}.wav'
        prefix_stats, _ = await run_tts_only(tts, prefix_chunk.text, prefix_path, args.timeout)
        release_prepared_state(model, prefix_state)
        rows.append({'mode': 'qwen_prefix_only_tts', 'prompt': args.prompt,
                     'prefix_text': prefix_chunk.text, 'prepare_ms': prefix_prepare_ms,
                     'output_token_ms': prefix_output_ms, 'wav': str(prefix_path),
                     **prefix_stats})

        # Prepared-state-resident: retain the prepared Qwen KV lease while
        # CosyVoice receives a complete fixed answer. No Qwen finalize runs.
        # This isolates whether resident prepared GPU state alone affects TTS.
        resident_text = concurrent_text
        resident_state, resident_prefix, resident_prepare_ms, resident_output_ms = await prepare_state(
            model, args.prompt, args.prepare_tokens)
        resident_path = output / f'qwen-prepared-state-resident-tts-{time.time_ns()}.wav'
        resident_stats, _ = await run_tts_only(tts, resident_text, resident_path, args.timeout)
        release_prepared_state(model, resident_state)
        rows.append({'mode': 'qwen_prepared_state_resident_tts', 'prompt': args.prompt,
                     'input_text': resident_text, 'prepared_prefix_text': resident_prefix.text,
                     'prepare_ms': resident_prepare_ms, 'output_token_ms': resident_output_ms,
                     'wav': str(resident_path), **resident_stats})

        report = {'python': sys.version, 'qwen_root': str(QWEN), 'model_dir': str(MODEL),
                  'cosyvoice_root': str(tts.root), 'cosyvoice_model_dir': os.environ.get('COSYVOICE_MODEL_DIR'),
                  'modes': rows}
        report_path = output / f'benchmark-tts-modes-{time.time_ns()}.json'
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print('\n' + json.dumps({'report': str(report_path), 'modes': rows}, ensure_ascii=False),
              file=sys.stderr, flush=True)
    finally:
        await tts.close()
        if model is not None:
            await asyncio.to_thread(model.close)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', default='你是谁呀？请简单介绍一下自己。')
    parser.add_argument('--tts-text', default='今天天气很好，我们一起出去散步吧。')
    parser.add_argument('--output-dir', default=str(BASE / 'outputs'))
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--prepare-tokens', type=int, default=15,
                        help='Prepared prefix size for prefix/state-resident modes')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--drop-caches-after-load', action='store_true',
                        help='Drop file cache after Qwen and each CosyVoice worker becomes ready; requires sudo -v')
    parser.add_argument('--debug-timing', action='store_true')
    args = parser.parse_args()
    asyncio.run(main(args))
