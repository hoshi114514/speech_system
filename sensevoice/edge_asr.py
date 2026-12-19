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
    Use another instance for another stream. No Python frontend/model is used.
    """

    def __init__(self, engine=None, frontend=None, plugin=None, *, binding_dir=None,
                 partial=True, partial_interval_ms=240, rms_threshold=200,
                 silence_ms=600, min_speech_ms=100, preroll_ms=200,
                 max_segment_ms=28000):
        self._lock = threading.Lock()
        self._runtime = None
        self._finished = False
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
        self._runtime = binding.StreamingRecognizer(
            str(self.engine), str(self.frontend), [str(self.plugin)],
            partial, partial_interval_ms, rms_threshold, silence_ms,
            min_speech_ms, preroll_ms, max_segment_ms)

    def _check(self):
        if self._runtime is None:
            raise RuntimeError("StreamingASR is closed")

    def accept_pcm16(self, pcm):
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
            return self._runtime.accept_pcm16(pcm)

    def finish(self):
        """Flush pending EOS and return events; subsequent calls return []."""
        with self._lock:
            self._check()
            if self._finished:
                return []
            events = self._runtime.finish()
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
