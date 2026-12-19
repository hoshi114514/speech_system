#!/usr/bin/env python3
"""Stream a 16kHz mono PCM16 WAV through the persistent native ASR model."""
import argparse
import json
from pathlib import Path
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_asr import StreamingASR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--engine")
    parser.add_argument("--frontend")
    parser.add_argument("--plugin")
    parser.add_argument("--binding-dir")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--partial-interval-ms", type=int, default=240)
    parser.add_argument("--chunk-samples", type=int, default=1600)
    args = parser.parse_args()
    if not 1 <= args.chunk_samples <= 480000:
        parser.error("--chunk-samples must be in [1,480000]")
    with wave.open(str(args.wav), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, 16000, "NONE"):
            parser.error("WAV must be uncompressed mono PCM16, 16000Hz")
        with StreamingASR(engine=args.engine, frontend=args.frontend, plugin=args.plugin,
                          binding_dir=args.binding_dir, partial=not args.final_only,
                          partial_interval_ms=args.partial_interval_ms) as asr:
            while True:
                pcm = audio.readframes(args.chunk_samples)
                if not pcm:
                    break
                for event in asr.accept_pcm16(pcm):
                    print(json.dumps(event, ensure_ascii=False), flush=True)
            for event in asr.finish():
                print(json.dumps(event, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
