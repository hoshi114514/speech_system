"""Deterministic speaker/duration-stratified AISHELL subsets; source data is read-only."""
import argparse
import hashlib
import json
import random
import wave
from collections import defaultdict
from pathlib import Path


def select(root, split, count, seed, transcripts):
    rng = random.Random(seed)
    speakers = sorted(p for p in (root / 'wav' / split).iterdir() if p.is_dir())
    rng.shuffle(speakers)
    pools = []
    for speaker_index, speaker in enumerate(speakers):
        candidates = sorted(speaker.glob('*.wav'))
        rng.shuffle(candidates)
        # Inspect only a bounded pool per speaker, not the entire corpus.
        buckets = defaultdict(list)
        for path in candidates[:max(24, count // max(1, len(speakers)) * 6)]:
            if path.stem not in transcripts:
                continue
            with wave.open(str(path)) as wav:
                if wav.getframerate() != 16000 or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    raise ValueError(f'Expected 16k mono PCM16: {path}')
                duration = wav.getnframes() / 16000
            if 0.5 <= duration <= 29:
                buckets[min(3, int(duration // 4))].append({
                    'id': path.stem, 'wav': str(path.resolve()), 'text': transcripts[path.stem],
                    'duration': duration, 'speaker': speaker.name, 'split': split,
                })
        pool = []
        bucket_order = sorted(buckets)
        if bucket_order:
            offset = speaker_index % len(bucket_order)
            bucket_order = bucket_order[offset:] + bucket_order[:offset]
        while any(buckets.values()):
            for bucket in bucket_order:
                if buckets[bucket]:
                    pool.append(buckets[bucket].pop())
        if pool:
            pools.append(pool)
    rows = []
    while len(rows) < count and any(pools):
        for pool in pools:
            if pool and len(rows) < count:
                rows.append(pool.pop(0))
    if len(rows) != count:
        raise ValueError(f'Only {len(rows)} eligible files; requested {count}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data1/aishell/data_aishell'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--calibration-count', type=int, default=256)
    parser.add_argument('--evaluation-count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20261218)
    args = parser.parse_args()
    if min(args.calibration_count, args.evaluation_count) < 1:
        parser.error('counts must be positive')
    lines = (args.root / 'transcript/aishell_transcript_v0.8.txt').read_text().splitlines()
    transcripts = {line.split(maxsplit=1)[0]: line.split(maxsplit=1)[1].replace(' ', '') for line in lines if len(line.split(maxsplit=1)) == 2}
    calibration = select(args.root, 'train', args.calibration_count, args.seed, transcripts)
    evaluation = select(args.root, 'test', args.evaluation_count, args.seed + 1, transcripts)
    assert not ({r['id'] for r in calibration} & {r['id'] for r in evaluation})
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {'seed': args.seed, 'root': str(args.root.resolve()), 'sampling': 'speaker round-robin; duration buckets 0-4/4-8/8-12/12+ seconds'}
    for name, rows in [('calibration', calibration), ('evaluation', evaluation)]:
        payload = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
        (args.output / f'{name}.jsonl').write_text(payload)
        meta[name] = {'count': len(rows), 'speakers': len({r['speaker'] for r in rows}), 'seconds': sum(r['duration'] for r in rows), 'sha256': hashlib.sha256(payload.encode()).hexdigest()}
    (args.output / 'sampling.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
