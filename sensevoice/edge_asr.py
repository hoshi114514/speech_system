"""Persistent native SenseVoice ASR; Python only transports PCM and events."""

import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
import threading

_ROOT = Path(__file__).resolve().parent
_BINDING_LOCK = threading.Lock()


def _path(value, env, default):
    return Path(value if value is not None else os.environ.get(env, default)).expanduser().resolve()


def _load_binding(binding_dir):
    """Load precisely the requested directory, not an unrelated sys.path module."""
    with _BINDING_LOCK:
        name = "_sensevoice_runtime"
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        path = binding_dir / (name + suffix)
        existing = sys.modules.get(name)
        if existing is not None:
            if Path(existing.__file__).resolve() != path.resolve():
                raise ImportError("A SenseVoice binding from another directory is already loaded")
            return existing
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"No native extension at {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
            return module
        except (ImportError, OSError) as exc:
            raise ImportError(
                f"Cannot load SenseVoice binding at {path}. Run scripts/build_python.sh "
                "with the same Python executable/ABI used by this application. Check "
                f"TensorRT/CUDA library paths. Original error: {exc}"
            ) from exc


class StreamingASR:
    """One loaded C++ model and one 16kHz mono PCM16 stream.

    Calls are serialized. Each returned list contains all events from that call;
    events replace the whole hypothesis for their segment (never append text).
    finish() flushes EOS once; close() discards pending audio without flushing.
    Reuse the loaded engine with start_task(task_id); reset(task_id) cancels
    without inference. Once task mode is enabled every input requires its id.
    Legacy callers that never start a task retain final-only/partial behavior.
    event_driven=True bypasses endpoint/periodic inference: accept only buffers
    up to 28s of exact PCM. recognize_snapshot explicitly recognizes a prefix,
    returns is_final=False, and keeps receiving; it is not a turn-end signal.
    """

    def __init__(self, engine=None, frontend=None, plugin=None, *, binding_dir=None,
                 partial=True, partial_interval_ms=240, rms_threshold=200,
                 silence_ms=600, min_speech_ms=100, preroll_ms=200,
                 max_segment_ms=28000, event_driven=False):
        self._lock = threading.Lock()
        self._runtime = None
        self._finished = False
        self._task_mode = False
        self._event_driven = event_driven
        if not isinstance(event_driven, bool):
            raise TypeError("event_driven must be bool")
        if not isinstance(partial, bool):
            raise TypeError("partial must be bool")
        for name, value, low, high in (
            ("partial_interval_ms", partial_interval_ms, 1, 28000),
            ("silence_ms", silence_ms, 10, 28000),
            ("min_speech_ms", min_speech_ms, 0, 28000),
            ("preroll_ms", preroll_ms, 0, 28000),
            ("max_segment_ms", max_segment_ms, 10, 28000),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low},{high}]")
        model_dir = _path(None, "SENSEVOICE_MODEL_DIR", _ROOT.parent / "models/sensevoice")
        self.engine = _path(engine, "SENSEVOICE_ENGINE", model_dir / "engines/ffn_awq_bf16_fsmnfp32.engine")
        self.frontend = _path(frontend, "SENSEVOICE_FRONTEND", model_dir / "assets/frontend.json")
        self.plugin = _path(plugin, "SENSEVOICE_PLUGIN", _ROOT / "build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so")
        self.binding_dir = _path(binding_dir, "SENSEVOICE_BINDING_DIR", _ROOT / "build/python")
        binding = _load_binding(self.binding_dir)
        options = {"event_driven": True} if event_driven else {}
        self._runtime = binding.StreamingRecognizer(
            str(self.engine), str(self.frontend), [str(self.plugin)],
            partial, partial_interval_ms, rms_threshold, silence_ms,
            min_speech_ms, preroll_ms, max_segment_ms, **options)

    def _check(self):
        if self._runtime is None:
            raise RuntimeError("StreamingASR is closed")

    @staticmethod
    def _task_id(task_id):
        if isinstance(task_id, bool) or not isinstance(task_id, (str, int)) or not str(task_id):
            raise ValueError("task_id must be a nonempty string or integer")
        return str(task_id)

    def start_task(self, task_id):
        """Discard stream state, not the engine; active same-id retry is a no-op."""
        with self._lock:
            self._check()
            if not hasattr(self._runtime, 'start_task'):
                raise RuntimeError('SenseVoice binding lacks task reset; rebuild scripts/build_python.sh')
            self._runtime.start_task(self._task_id(task_id))
            self._task_mode = True
            self._finished = False

    def reset(self, task_id=None):
        """Cancel/discard without final inference; task ids cannot be reused."""
        with self._lock:
            self._check()
            self._runtime.reset('' if task_id is None else self._task_id(task_id))
            self._finished = False

    cancel_task = reset

    def accept_pcm16(self, pcm, task_id=None):
        """Accept bytes (PCM16LE) or a 1D contiguous native signed int16 buffer.

        Lists, bytearray, uint16/float buffers, odd bytes, and noncontiguous views
        are rejected. No NumPy dependency; memoryview(array('h', ...)) works.
        """
        # Lock in Python BEFORE entering native code; threading.Lock waits with
        # the GIL released. The binding also serializes direct native callers.
        with self._lock:
            self._check()
            if self._finished:
                raise RuntimeError("StreamingASR has finished")
            if task_id is None:
                return self._runtime.accept_pcm16(pcm)
            return self._runtime.accept_pcm16(pcm, self._task_id(task_id))

    def recognize_snapshot(self, task_id=None, *, sample_end=None,
                           processed_through_sample=None, snapshot_id=None):
        """Recognize [0, sample_end) now, without finishing or freezing PCM.

        Event-driven mode only. End offsets are exclusive, task-local samples;
        processed_through_sample is an alias for sample_end. Omit both for the
        current received length. The native prefix cache prevents repeat engine
        calls, including a later finish of the same PCM. snapshot_id is optional
        correlation metadata; reusing one for a different prefix is rejected.
        Returns [] for empty PCM, otherwise one full hypothesis, is_final=False.
        No synthetic silence is added; final-style LFR tail padding is recomputed.
        """
        with self._lock:
            self._check()
            if not self._event_driven:
                raise RuntimeError("recognize_snapshot requires event_driven=True")
            if self._finished:
                raise RuntimeError("StreamingASR has finished")
            for value in (sample_end, processed_through_sample):
                if value is not None and (isinstance(value, bool) or
                        not isinstance(value, int) or not 0 <= value < 2**64-1):
                    raise ValueError("sample offsets must be nonnegative integers below UINT64_MAX")
            if (sample_end is not None and processed_through_sample is not None
                    and sample_end != processed_through_sample):
                raise ValueError("sample_end and processed_through_sample disagree")
            end = sample_end if sample_end is not None else processed_through_sample
            sid = '' if snapshot_id is None else self._task_id(snapshot_id)
            return self._runtime.recognize_snapshot(
                '' if task_id is None else self._task_id(task_id),
                2**64-1 if end is None else end, sid)

    @property
    def inference_count(self):
        """Lifetime native engine enqueue count (also across task resets)."""
        with self._lock:
            self._check()
            return self._runtime.inference_count

    def finish(self, task_id=None):
        """Close input and emit final once; subsequent calls return [].

        Event-driven: recognize all received PCM only if not already cached,
        then emit one is_final=True event (empty PCM emits nothing). Explicit
        finish, unlike snapshots, closes reception; it is not a turn detector.
        """
        with self._lock:
            self._check()
            # Task validation must still run on repeated/stale finish calls.
            if task_id is None and self._finished and not self._task_mode:
                return []
            events = (self._runtime.finish() if task_id is None else
                      self._runtime.finish(self._task_id(task_id)))
            self._finished = True
            return events

    def close(self):
        """Release native resources, without implicit finish; idempotent."""
        with self._lock:
            if self._runtime is not None:
                self._runtime.close()
                self._runtime = None

    def __enter__(self):
        with self._lock:
            self._check()
        return self

    def __exit__(self, *_):
        self.close()
