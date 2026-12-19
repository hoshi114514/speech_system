"""Native integration tests; opt in with SENSEVOICE_TEST_NATIVE=1.

Set SENSEVOICE_ENGINE/FRONTEND/PLUGIN and optionally SENSEVOICE_BINDING_DIR,
SENSEVOICE_TEST_CLI, SENSEVOICE_TEST_PCM for target-specific artifact paths.
Only the parity oracle launches the CLI; the Python API calls C++ in-process.
"""
from array import array
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_asr import StreamingASR


class WrapperTests(unittest.TestCase):
    def test_bad_options_before_loading(self):
        for options in ({"partial": 1}, {"partial_interval_ms": 0}, {"partial_interval_ms": True}):
            with self.assertRaises((TypeError, ValueError)):
                StreamingASR(**options)

    def test_load_once_and_lifecycle(self):
        class Runtime:
            def __init__(self, *args):
                self.finished = self.closed = 0
            def accept_pcm16(self, pcm):
                return []
            def finish(self):
                self.finished += 1
                return []
            def close(self):
                self.closed += 1
        class Binding:
            StreamingRecognizer = Runtime
        with patch("edge_asr._load_binding", return_value=Binding) as load:
            with StreamingASR() as asr:
                runtime = asr._runtime
                self.assertEqual(asr.accept_pcm16(b""), [])
                self.assertEqual(asr.finish(), [])
                self.assertEqual(asr.finish(), [])
                self.assertEqual(runtime.finished, 1)
                with self.assertRaisesRegex(RuntimeError, "finished"):
                    asr.accept_pcm16(b"")
            asr.close()
            self.assertEqual(runtime.closed, 1)
            self.assertEqual(load.call_count, 1)
            for fn in (asr.finish, lambda: asr.accept_pcm16(b""), asr.__enter__):
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    fn()


@unittest.skipUnless(os.environ.get("SENSEVOICE_TEST_NATIVE") == "1", "native opt-in")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pcm = Path(os.environ["SENSEVOICE_TEST_PCM"]).read_bytes()
        cls.cli = os.environ.get("SENSEVOICE_TEST_CLI", str(ROOT / "build/sensevoice-run"))

    def oracle(self, partial, pcm=None):
        args = [self.cli, "--engine", os.environ["SENSEVOICE_ENGINE"],
                "--frontend", os.environ["SENSEVOICE_FRONTEND"],
                "--plugin", os.environ["SENSEVOICE_PLUGIN"], "--stdin-pcm", "1",
                "--partial", str(int(partial)), "--chunk-samples", "1600"]
        result = subprocess.run(args, input=self.pcm if pcm is None else pcm,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def run_pcm(self, asr, pcm, chunk=3200, buffer=False):
        out = []
        for start in range(0, len(pcm), chunk):
            block = pcm[start:start + chunk]
            if buffer:
                samples = array("h")
                samples.frombytes(block)
                if sys.byteorder != "little":
                    samples.byteswap()
                block = memoryview(samples)
            out.extend(asr.accept_pcm16(block))
        out.extend(asr.finish())
        self.assertEqual(asr.finish(), [])
        return out

    def compare(self, actual, expected, partial):
        keys = ["segment", "start_sample", "end_sample", "text", "token_ids",
                "feature_frames", "output_frames"]
        if partial:
            keys += ["revision", "is_final"]
        self.assertEqual([{k: e[k] for k in keys} for e in actual],
                         [{k: e[k] for k in keys} for e in expected])

    def test_partial_and_final_parity(self):
        for partial in (True, False):
            expected = self.oracle(partial)
            with StreamingASR(partial=partial) as asr:
                actual = self.run_pcm(asr, self.pcm, buffer=not partial)
                self.compare(actual, expected, partial)
                finals = [e for e in actual if e["is_final"]]
                self.assertEqual(len(finals), 2)
                if partial:
                    self.assertTrue(any(not e["is_final"] for e in actual))
                for segment in {e["segment"] for e in actual}:
                    events = [e for e in actual if e["segment"] == segment]
                    self.assertEqual([e["revision"] for e in events], list(range(len(events))))
                    self.assertTrue(events[-1]["is_final"])
                with self.assertRaisesRegex(RuntimeError, "finished"):
                    asr.accept_pcm16(b"")
            with self.assertRaisesRegex(RuntimeError, "closed"):
                asr.finish()

    def test_silence_validation(self):
        with StreamingASR() as asr:
            for bad in (b"x", [1, 2], "pcm", bytearray(4), array("f", [0]),
                        array("H", [0]), memoryview(array("h", [0]*8))[::2],
                        memoryview(bytearray(8)).cast("h", shape=[2, 2])):
                with self.assertRaises((TypeError, ValueError)):
                    asr.accept_pcm16(bad)
            self.assertEqual(asr.accept_pcm16(b""), [])
            self.assertEqual(asr.accept_pcm16(memoryview(array("h"))), [])
            self.assertEqual(asr.accept_pcm16(bytes(32000)), [])
            self.assertEqual(asr.finish(), [])

    def test_eos_without_trailing_silence_and_chunk_independence(self):
        # Find end of last voiced 10ms block, leaving an active final segment.
        samples = array("h"); samples.frombytes(self.pcm)
        if sys.byteorder != "little": samples.byteswap()
        end = 0
        for start in range(0, len(samples), 160):
            block = samples[start:start+160]
            if sum(s*s for s in block) > len(block)*200*200:
                end = start + len(block)
        pcm = self.pcm[:end*2]
        expected = self.oracle(True, pcm)
        with StreamingASR() as asr:
            actual = self.run_pcm(asr, pcm, chunk=1278)
            self.compare(actual, expected, True)
            self.assertEqual(len([e for e in actual if e["is_final"]]), 2)

    def test_concurrent_close(self):
        asr = StreamingASR()
        errors = []
        started = threading.Event()
        def feed():
            started.set()
            try:
                asr.accept_pcm16(self.pcm)
            except RuntimeError as exc:
                if "closed" not in str(exc): errors.append(exc)
        worker = threading.Thread(target=feed, daemon=True)
        worker.start(); started.wait()
        asr.close()
        worker.join(30)
        self.assertFalse(worker.is_alive(), "close/accept deadlock")
        self.assertEqual(errors, [])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            asr.accept_pcm16(b"")


if __name__ == "__main__":
    unittest.main()
