"""Run the actual third-party StreamingSenseVoice and record partial revisions."""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=20)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('New output directory required')
    args.output.mkdir(parents=True)
    sys.path.insert(0,str(args.repo.resolve()))
    from streaming_sensevoice import StreamingSenseVoice
    started=time.perf_counter()
    with torch.inference_mode():
        model=StreamingSenseVoice(model=str(args.model.resolve()),device='cuda:0',
                                  language='zh',textnorm=False,beam_size=1,
                                  chunk_size=4,max_history=0)
        rows=[json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()][:args.limit]
        utterances=[]
        with (args.output/'partials.jsonl').open('w') as log:
            for row in rows:
                model.reset()
                pcm,sr=sf.read(row['wav'],dtype='float32')
                if sr!=16000 or pcm.ndim!=1:raise ValueError('Expected mono16k')
                samples=(pcm*32768).tolist()
                previous='';events=[];revisions=[]
                for offset in range(0,len(samples),1600):
                    end=min(offset+1600,len(samples));final=end==len(samples)
                    for result in model.streaming_inference(samples[offset:end],final):
                        text=result['text']
                        prefix=text.startswith(previous)
                        common=0
                        for a,b in zip(previous,text):
                            if a!=b:break
                            common+=1
                        event={'id':row['id'],'audio_seconds':end/sr,'is_final':final,
                               'text':text,'previous':previous,'extends_previous':prefix,
                               'common_prefix_characters':common,
                               'retracted_characters':len(previous)-common if not prefix else 0}
                        events.append(event)
                        if previous and not prefix:revisions.append(event)
                        log.write(json.dumps(event,ensure_ascii=False)+'\n');log.flush()
                        previous=text
                report={'id':row['id'],'reference':row['text'],'final_text':previous,
                        'partial_events':len(events),'revision_events':len(revisions),
                        'has_revision':bool(revisions),'first_revision':revisions[0] if revisions else None}
                utterances.append(report)
                (args.output/'progress.json').write_text(json.dumps(utterances,ensure_ascii=False,indent=2)+'\n')
                print(json.dumps(report,ensure_ascii=False),flush=True)
    summary={'implementation':'actual third_part/streaming-sensevoice, unmodified',
             'model':str(args.model.resolve()),'precision':'loaded PT default, no quantization',
             'PCM_chunk_ms':100,'trigger_new_feature_frames':4,'max_history':0,'decoder':'greedy',
             'utterances':len(utterances),'utterances_with_revision':sum(r['has_revision'] for r in utterances),
             'revision_events':sum(r['revision_events'] for r in utterances),
             'revision_definition':'nonempty previous full hypothesis is not a prefix of next full hypothesis',
             'elapsed_seconds_including_load':time.perf_counter()-started,
             'results':utterances}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
