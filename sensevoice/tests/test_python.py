"""Dependency-free tests for data selection, scoring, and safety gates."""
import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

PYTHON = Path(__file__).resolve().parents[1] / 'python'
sys.path.insert(0, str(PYTHON))
from evaluate import edit_distance, normalize, score
from prepare_aishell import select


class ScoreTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize('<|zh|>你 好，世界！'), '你好世界')

    def test_edit_distance(self):
        self.assertEqual(edit_distance('你好世界', '你好世'), 1)
        self.assertEqual(edit_distance('', 'abc'), 3)
        self.assertEqual(edit_distance('abc', ''), 3)

    def test_cer(self):
        result = score([{'reference': '你好', 'text': '你号'}])
        self.assertEqual(result['cer'], .5)


class SamplingTests(unittest.TestCase):
    def test_reproducible_and_source_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcripts = {}
            for speaker in range(3):
                for index in range(4):
                    path = root / 'wav' / 'train' / str(speaker) / f'{speaker}_{index}.wav'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with wave.open(str(path), 'wb') as f:
                        f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                        f.writeframes(b'\x00\x00' * (16000 * (index + 1)))
                    transcripts[path.stem] = '测试'
            first = select(root, 'train', 6, 42, transcripts)
            self.assertEqual(first, select(root, 'train', 6, 42, transcripts))
            self.assertEqual(len({r['id'] for r in first}), 6)
            self.assertEqual(len({r['speaker'] for r in first}), 3)
            self.assertEqual(len(list(root.glob('wav/train/*/*.wav'))), 12)


if __name__ == '__main__':
    unittest.main()
