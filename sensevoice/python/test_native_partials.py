"""Actual CLI partial/final tests against identical final-only engine output."""
import argparse
import json
import subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    if a.output.exists():raise FileExistsError('Use new report directory')
    a.output.mkdir(parents=True)
    base=[str(root/'sensevoice/build/native/sensevoice-run'),
          '--engine',str(root/'models/engines/ffn_awq_bf16_fsmnfp32.engine'),
          '--plugin',str(root/'sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so'),
          '--frontend',str(root/'models/assets/frontend.json'),'--endpoint','1']
    fixtures=root/'reports/native_stream_fixtures'
    def run(name,source,chunk,partial):
        cmd=base+['--wav',str(fixtures/source),'--chunk-samples',str(chunk),
                  '--partial',str(int(partial)),'--partial-interval-ms','240']
        r=subprocess.run(cmd,capture_output=True,timeout=90)
        (a.output/(name+'.jsonl')).write_bytes(r.stdout)
        (a.output/(name+'.stderr')).write_bytes(r.stderr)
        if r.returncode:raise RuntimeError(f'{name} exit {r.returncode}: {r.stderr[-1000:]!r}')
        return [json.loads(s) for s in r.stdout.splitlines() if s.strip()]
    def canonical(rows):
        return [{k:v for k,v in row.items() if k not in ('inference_ms','id')} for row in rows]
    baseline=run('final_only','two_utterances.wav',1600,False)
    expected=None;stats=[]
    for chunk in (320,1600,5120):
        events=run(f'partial_{chunk}','two_utterances.wav',chunk,True)
        if not any(not x['is_final'] for x in events):raise AssertionError('No partial emitted')
        final=[x for x in events if x['is_final']]
        if len(final)!=len(baseline):raise AssertionError('Wrong number of finals')
        for left,right in zip(final,baseline):
            for k in ('segment','start_sample','end_sample','text','token_ids','feature_frames','output_frames'):
                if left[k]!=right[k]:raise AssertionError(f'Final differs in {k}')
        last={};finished=set();revisions=0
        for x in events:
            segment=x['segment']
            if segment in finished:raise AssertionError('Event after final')
            if segment in last:
                old=last[segment]
                if x['revision']<=old['revision']:raise AssertionError('Non-monotonic revision')
                if old['text'] and not x['text'].startswith(old['text']):revisions+=1
            last[segment]=x
            if x['is_final']:finished.add(segment)
        if expected is None:expected=canonical(events)
        elif canonical(events)!=expected:raise AssertionError('Partial sequence depends on PCM chunk size')
        stats.append({'chunk_samples':chunk,'events':len(events),'finals':len(final),'nonprefix_text_changes':revisions})
    if run('silence','silence.wav',1600,True):raise AssertionError('Silence emitted events')
    tail=run('tail','tail_flush.wav',5120,True)
    if sum(x['is_final'] for x in tail)!=1:raise AssertionError('EOS final missing/duplicated')
    result={'status':'partial_final_runtime_checks_passed','results':stats,
            'silence_empty':True,'EOS_final_once':True,'encoder_cache':False,
            'semantics':'cumulative_segment_recompute_revisable_full_hypothesis',
            'scope':'desktop prerecorded fixtures, not real-time throughput/Jetson'}
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
