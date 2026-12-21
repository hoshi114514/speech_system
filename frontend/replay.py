"""16 kHz mono PCM16 WAV real-time replay; no ASR/LLM/TTS dependencies."""
import argparse
import json
from pathlib import Path
import time
import wave
import numpy as np
from frontend import StreamingFrontend

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--audio', required=True)
p.add_argument('--models', type=Path, required=True)
p.add_argument('--tail-ms', type=int, default=500)
a = p.parse_args()
with wave.open(a.audio, 'rb') as f:
    if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
        p.error('WAV must be 16 kHz mono PCM16; convert/resample before replay')
    audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32)/32768
if a.tail_ms < 0:
    p.error('tail-ms must be nonnegative')
audio = np.concatenate((audio, np.zeros(round(a.tail_ms*16), np.float32)))
print(json.dumps(dict(appended_silence_ms=a.tail_ms, actions='events only, no real LLM/TTS')))
with StreamingFrontend(a.models) as frontend:
    clock = time.monotonic()
    for start in range(0, len(audio), 512):
        chunk = audio[start:start+512]
        chunk = np.pad(chunk, (0, 512-len(chunk)))
        time.sleep(max(0, clock+(start+512)/16000-time.monotonic()))
        for event in frontend.feed(chunk):
            print(json.dumps(event, ensure_ascii=False), flush=True)
