"""Check real C++ WAV/PCM segmented outputs across chunk sizes and EOS.

Uses only generated test fixtures and a prebuilt C++ runner; does not launch a
server, download dependencies, modify weights or rebuild an engine.
"""
import argparse
import json
import subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runner',type=Path,required=True)
    p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--plugin',type=Path,required=True)
    p.add_argument('--frontend',type=Path,required=True)
    p.add_argument('--fixtures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a new report directory')
    args.output.mkdir(parents=True)
    base=[str(args.runner.resolve()),'--engine',str(args.engine.resolve()),
          '--plugin',str(args.plugin.resolve()),'--frontend',str(args.frontend.resolve()),
          '--language','3','--textnorm','15','--endpoint','1','--max-segment-ms','28000']
    reports=[]
    def run(name,extra,pcm=None):
        command=base+extra
        result=subprocess.run(command,input=pcm,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
        (args.output/(name+'.jsonl')).write_bytes(result.stdout)
        (args.output/(name+'.stderr.log')).write_bytes(result.stderr)
        if result.returncode:raise RuntimeError(f'{name} exit {result.returncode}: {result.stderr[-2000:]!r}')
        rows=[json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        for row in rows:
            if not isinstance(row['text'],str) or not isinstance(row['token_ids'],list):
                raise ValueError('Wrong JSONL text/token contract')
            if row['end_sample']<=row['start_sample'] or row['feature_frames']<1:
                raise ValueError('Invalid segment/feature length')
        reports.append({'case':name,'segments':len(rows),'texts':[r['text'] for r in rows]})
        print(json.dumps(reports[-1],ensure_ascii=False),flush=True)
        return rows
    def canonical(rows):
        # Source id differs between WAV name and stdin, timing can vary.
        keys=('segment','start_sample','end_sample','text','token_ids','feature_frames','output_frames')
        return [{k:r[k] for k in keys} for r in rows]
    expected=None
    for chunk in (320,1600,5120):
        rows=run(f'wav_chunk_{chunk}',['--wav',str((args.fixtures/'two_utterances.wav').resolve()),'--chunk-samples',str(chunk)])
        if len(rows)<2:raise AssertionError('Expected at least two finalized utterances')
        if expected is None:expected=canonical(rows)
        elif canonical(rows)!=expected:raise AssertionError('Segment/text output changed with WAV chunk size')
    pcm=(args.fixtures/'two_utterances.pcm').read_bytes()
    rows=run('stdin_two_utterances',['--stdin-pcm','1','--chunk-samples','1600'],pcm)
    if canonical(rows)!=expected:raise AssertionError('PCM stdin differs from identical WAV samples')
    for kind in ('wav','pcm'):
        extra=['--wav',str((args.fixtures/'silence.wav').resolve())] if kind=='wav' else ['--stdin-pcm','1']
        pcm=None if kind=='wav' else (args.fixtures/'silence.pcm').read_bytes()
        if run('silence_'+kind,extra,pcm):raise AssertionError('Silence must not emit speech')
    tail_wav=run('tail_flush_wav',['--wav',str((args.fixtures/'tail_flush.wav').resolve()),'--chunk-samples','320'])
    tail_pcm=run('tail_flush_pcm',['--stdin-pcm','1','--chunk-samples','5120'],(args.fixtures/'tail_flush.pcm').read_bytes())
    if not tail_wav or canonical(tail_wav)!=canonical(tail_pcm):raise AssertionError('EOS tail missing or chunk-dependent')
    long_rows=run('long_input_cap',['--wav',str((args.fixtures/'long_tone.wav').resolve()),'--chunk-samples','1600'])
    if len(long_rows)<2 or any(r['end_sample']-r['start_sample']>28000*16 or r['feature_frames']>480 for r in long_rows):
        raise AssertionError('Long input not split into profile-bounded segments')
    report={'status':'CXX_segmented_WAV_and_PCM_tests_passed','results':reports,
            'real_model_engine':str(args.engine),'native_incremental_encoder':False,
            'streaming_semantics':'bounded_PCM_input_energy_endpoint_final_text_per_segment',
            'scope':'desktop prerecorded PCM fixtures, not microphone realtime or Jetson verification'}
    (args.output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
