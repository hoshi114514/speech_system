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

    def test_task_starts_never_reload_binding_or_model(self):
        class Runtime:
            loads = 0
            def __init__(self, *args):
                Runtime.loads += 1
                self.starts = []
            def start_task(self, task_id):
                self.starts.append(task_id)
            def reset(self, task_id):
                pass
            def close(self):
                pass
        class Binding:
            StreamingRecognizer = Runtime
        with patch('edge_asr._load_binding', return_value=Binding) as load:
            with StreamingASR() as asr:
                asr.start_task(1)
                asr.reset(1)
                asr.start_task(2)
                self.assertEqual(asr._runtime.starts, ['1', '2'])
                self.assertEqual(Runtime.loads, 1)
                self.assertEqual(load.call_count, 1)

    def test_event_snapshot_transport_and_validation(self):
        from unittest.mock import Mock
        runtime = Mock()
        runtime.recognize_snapshot.return_value = [{'is_final': False}]
        binding = Mock()
        binding.StreamingRecognizer.return_value = runtime
        with patch('edge_asr._load_binding', return_value=binding):
            with StreamingASR(event_driven=True) as asr:
                self.assertEqual(binding.StreamingRecognizer.call_args.kwargs, {'event_driven': True})
                asr.start_task(7)
                self.assertEqual(asr.recognize_snapshot(7, processed_through_sample=160,
                                                       snapshot_id=3), [{'is_final': False}])
                runtime.recognize_snapshot.assert_called_once_with('7', 160, '3')
                for options in ({'sample_end': -1}, {'sample_end': True},
                                {'sample_end': 2**64-1}, {'snapshot_id': ''},
                                {'sample_end': 1, 'processed_through_sample': 2}):
                    with self.assertRaises(ValueError):
                        asr.recognize_snapshot(7, **options)
                self.assertEqual(runtime.recognize_snapshot.call_count, 1)
                asr.finish(7)
                with self.assertRaisesRegex(RuntimeError, 'finished'):
                    asr.recognize_snapshot(7)
        with patch('edge_asr._load_binding', return_value=binding):
            with StreamingASR() as asr:
                with self.assertRaisesRegex(RuntimeError, 'event_driven'):
                    asr.recognize_snapshot()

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

    def test_task_reset_keeps_model_and_restarts_counters(self):
        # Interrupt an active segment including a non-frame-aligned PCM tail.
        for partial in (True, False):
            with StreamingASR(partial=partial) as asr:
                native = asr._runtime
                asr.start_task('old')
                asr.accept_pcm16(self.pcm[:32002], task_id='old')
                asr.start_task('new')
                self.assertIs(asr._runtime, native)
                for stale in (None, 'old'):
                    with self.assertRaises(RuntimeError):
                        asr.accept_pcm16(b'\0\0', task_id=stale)
                with self.assertRaises(RuntimeError):
                    asr.finish(task_id='old')
                actual = []
                for start in range(0, len(self.pcm), 3200):
                    if start == 3200:
                        asr.start_task('new')  # idempotent retry must retain PCM
                    actual.extend(asr.accept_pcm16(self.pcm[start:start+3200], task_id='new'))
                actual.extend(asr.finish(task_id='new'))
                with self.assertRaisesRegex(RuntimeError, 'reused'):
                    asr.start_task('new')
                with self.assertRaisesRegex(RuntimeError, 'reused'):
                    asr.start_task('old')
                self.assertEqual(asr.finish(task_id='new'), [])
                self.assertTrue(all(e['task_id'] == 'new' for e in actual))
                self.assertEqual(actual[0]['segment'], 0)
                self.assertEqual(actual[0]['revision'], 0)
                self.compare(actual, self.oracle(partial), partial)
                asr.start_task('cancel')
                asr.accept_pcm16(self.pcm[:32002], task_id='cancel')
                asr.reset('cancel')
                asr.reset('cancel')
                self.assertEqual(asr.finish('cancel'), [])
                with self.assertRaises(RuntimeError):
                    asr.accept_pcm16(b'\0\0', task_id='cancel')
                asr.start_task('cap')
                asr.accept_pcm16(bytes(28*32000), task_id='cap')
                with self.assertRaisesRegex(RuntimeError, '28 seconds'):
                    asr.accept_pcm16(b'\0\0', task_id='cap')
                asr.reset('cap')

    def test_event_driven_snapshots_and_lifecycle(self):
        # Includes real speech plus internal pauses: Endpoint must never run.
        for partial in (True, False):
            with StreamingASR(event_driven=True, partial=partial, max_segment_ms=100,
                              min_speech_ms=0, preroll_ms=0) as asr:
                asr.start_task('a')
                native = asr._runtime
                self.assertEqual(asr.recognize_snapshot('a'), [])
                self.assertEqual(asr.inference_count, 0)
                split = min(32002, len(self.pcm)//2*2)
                for start in range(0, split, 1278):
                    self.assertEqual(asr.accept_pcm16(self.pcm[start:min(start+1278, split)], 'a'), [])
                self.assertEqual(asr.inference_count, 0)
                first = asr.recognize_snapshot('a', snapshot_id='first')[0]
                self.assertFalse(first['is_final'])
                self.assertEqual(first['processed_through_sample'], split//2)
                self.assertEqual(first['sample_end'], split//2)
                self.assertEqual(first['end_sample'], split//2)
                self.assertGreater(first['output_frames'], 0)
                self.assertEqual(asr.inference_count, 1)
                self.assertEqual(asr.recognize_snapshot('a', snapshot_id='first'), [first])
                self.assertEqual(asr.inference_count, 1)
                alias = asr.recognize_snapshot('a', processed_through_sample=split//2,
                                               snapshot_id='same-pcm-other-id')[0]
                self.assertEqual(alias['token_ids'], first['token_ids'])
                self.assertEqual(alias['revision'], first['revision'])
                self.assertEqual(asr.inference_count, 1)
                asr.start_task('a')  # retry must not clear cache/PCM
                self.assertEqual(asr.accept_pcm16(self.pcm[split:], 'a'), [])
                with self.assertRaises(ValueError):
                    asr.recognize_snapshot('a', snapshot_id='first')
                with self.assertRaises((ValueError, RuntimeError)):
                    asr.recognize_snapshot('a', sample_end=len(self.pcm))
                self.assertEqual(asr.recognize_snapshot('a', sample_end=split//2,
                                                        snapshot_id='first'), [first])
                self.assertEqual(asr.inference_count, 1)
                full = asr.recognize_snapshot('a', snapshot_id='full')[0]
                self.assertEqual(asr.inference_count, 2)
                self.assertEqual(full['end_sample'], len(self.pcm)//2)
                self.assertGreater(full['feature_frames'], first['feature_frames'])
                final = asr.finish('a')[0]
                self.assertTrue(final['is_final'])
                self.assertEqual(final['token_ids'], full['token_ids'])
                self.assertEqual(asr.inference_count, 2)
                self.assertEqual(asr.finish('a'), [])
                asr.start_task('b')
                self.assertIs(asr._runtime, native)
                self.assertEqual(asr.recognize_snapshot('b'), [])
                for stale in (None, 'a'):
                    with self.assertRaises(RuntimeError):
                        asr.recognize_snapshot(stale)
                asr.accept_pcm16(self.pcm[:split], 'b')
                b = asr.recognize_snapshot('b', snapshot_id='first')[0]
                self.assertEqual(b['token_ids'], first['token_ids'])
                self.assertEqual(b['task_id'], 'b')
                self.assertEqual(asr.inference_count, 3)
                asr.reset('b')
                self.assertEqual(asr.finish('b'), [])
                self.assertEqual(asr.inference_count, 3)
                asr.start_task('empty')
                self.assertEqual(asr.finish('empty'), [])
                self.assertEqual(asr.inference_count, 3)
                asr.start_task('finish_without_snapshot')
                asr.accept_pcm16(self.pcm[:split], 'finish_without_snapshot')
                self.assertEqual(len(asr.finish('finish_without_snapshot')), 1)
                self.assertEqual(asr.inference_count, 4)
                asr.start_task('cap')
                self.assertEqual(asr.accept_pcm16(bytes(448000*2), 'cap'), [])
                self.assertEqual(asr.inference_count, 4)
                with self.assertRaisesRegex(RuntimeError, '28 seconds'):
                    asr.accept_pcm16(b'\0\0', 'cap')
                asr.reset('cap')
                self.assertEqual(asr.inference_count, 4)

    def test_direct_native_snapshot_close_mutex(self):
        with StreamingASR(event_driven=True) as asr:
            native = asr._runtime
            native.start_task('direct')
            native.accept_pcm16(self.pcm, 'direct')
            errors = []
            barrier = threading.Barrier(3)
            def snapshot():
                barrier.wait()
                try:
                    native.recognize_snapshot('direct')
                except RuntimeError as exc:
                    if 'closed' not in str(exc): errors.append(exc)
            workers = [threading.Thread(target=snapshot, daemon=True) for _ in range(2)]
            for worker in workers: worker.start()
            barrier.wait()
            native.close()
            for worker in workers:
                worker.join(30)
                self.assertFalse(worker.is_alive(), 'direct binding GIL/mutex deadlock')
            self.assertEqual(errors, [])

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
