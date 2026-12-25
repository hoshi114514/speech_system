"""Experimental bounded-feature windows; frame-based seam, not production merge.

Same FP32 model/frontend for full/3s/5s. Reuse full-utterance frontend features
only as an offline controlled experiment (NOT an online frontend equivalence
claim). Final features can contain tail padding. No deployed code is changed.
"""
import argparse,json,sys,time,math
from pathlib import Path
import torch
from model_adapter import load_model,features,decode
from evaluate import score


def stitch(previous, current, start):
    # Freeze previously decoded token runs whose peak/start lies before window.
    return [x for x in previous if x[0]<start]+current


def runs(ids,start):
    result=[];prev=-1
    for i,token in enumerate(ids):
        if token!=prev and token!=0:result.append((start+i,int(token)))
        prev=token
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    model,frontend,tokenizer,_=load_model(a.model,precision='fp32')
    rows=[json.loads(s) for s in a.manifest.read_text().splitlines() if s.strip()]
    rows=sorted([r for r in rows if r['duration']>=6],key=lambda r:r['duration'],reverse=True)[:a.limit]
    if not rows:raise ValueError('No >=6 second utterances')
    results={k:[] for k in ('full','3s','5s')};timings={k:[] for k in results}
    with torch.inference_mode(),(a.output/'events.jsonl').open('w') as log:
        # Warm CUDA/model before any timing.
        feat,_=features(rows[0]['wav'],frontend)
        def infer(x):
            n=x.shape[1];return model(x,torch.tensor([n],device='cuda',dtype=torch.int32),torch.tensor([3],device='cuda',dtype=torch.int32),torch.tensor([15],device='cuda',dtype=torch.int32))
        infer(feat[:,:min(32,feat.shape[1])].cuda());torch.cuda.synchronize()
        for row in rows:
            feat,_=features(row['wav'],frontend);feat=feat.cuda();total=feat.shape[1]
            ends=list(range(4,total,4))+[total]
            states={k:[] for k in results};texts={k:'' for k in results};elapsed={k:0. for k in results};revision={k:0 for k in results}
            for end in ends:
                for mode in results:
                    width=total if mode=='full' else int(mode[:-1])*1000//60
                    start=max(0,end-width)
                    torch.cuda.synchronize();begin=time.perf_counter()
                    logits,length=infer(feat[:,start:end]);torch.cuda.synchronize()
                    ms=(time.perf_counter()-begin)*1000;timings[mode].append(ms);elapsed[mode]+=ms
                    acoustic=logits[0,4:int(length[0])]
                    if not torch.isfinite(acoustic).all():raise FloatingPointError(row['id'])
                    ids=acoustic.argmax(-1).tolist();current=runs(ids,start)
                    old=states[mode]
                    # Deliberately do not suppress an equal-token seam using
                    # text alone: the preceding raw frame may have been blank.
                    # This baseline can duplicate seam-spanning runs; measure
                    # that error instead of silently deleting real repetitions.
                    frozen=[x for x in old if x[0]<start]
                    states[mode]=frozen+current
                    text=tokenizer.decode([x[1] for x in states[mode]])
                    if texts[mode] and not text.startswith(texts[mode]):revision[mode]+=1
                    log.write(json.dumps({'id':row['id'],'mode':mode,'window_start_frame':start,'end_frame':end,'final':end==total,'text':text,'inference_ms':ms},ensure_ascii=False)+'\n')
                    texts[mode]=text
            for mode in results:
                result={'id':row['id'],'reference':row['text'],'text':texts[mode],'duration':row['duration'],'prefix_calls':len(ends),'total_model_ms':elapsed[mode],'nonprefix_changes':revision[mode]}
                results[mode].append(result)
            print(json.dumps({'id':row['id'],'reference':row['text'],'outputs':texts},ensure_ascii=False),flush=True)
    summary={'scope':'offline_FP32_control_NOT_actual_online_or_quantized_TRT','selection':'longest >=6s dev utterances','update_feature_frames':4,'frame_ms':60,'merge':'freeze token runs starting before window, replace overlap; no text-only deduplication, seam-spanning runs may duplicate','online_frontend_verified':False,'results':{}}
    for mode,data in results.items():
        t=sorted(timings[mode]);summary['results'][mode]={**score(data),'model_ms_mean':sum(t)/len(t),'model_ms_p95':t[min(len(t)-1,int(.95*len(t)))],'total_model_seconds':sum(t)/1000,'repeated_model_compute_RTF':sum(t)/1000/sum(r['duration'] for r in data),'nonprefix_changes':sum(r['nonprefix_changes'] for r in data)}
        (a.output/(mode+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data))
    (a.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
