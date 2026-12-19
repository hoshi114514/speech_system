"""Measure one native WAV invocation; cold-start wall/CPU and sampled GPU only.

GNU time measures the runner (not the sampler). nvidia-smi measurements are
whole-device snapshots and short kernels can be missed; never label as exact
process GPU utilization or transient allocation peak.
"""
import argparse
import json
import re
import subprocess
import threading
import time
import wave
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--wav',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    if a.output.exists():raise FileExistsError('Use a new report directory')
    a.output.mkdir(parents=True)
    with wave.open(str(a.wav),'rb') as f:duration=f.getnframes()/f.getframerate()
    query=['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,utilization.memory','--format=csv,noheader,nounits','-i','0']
    def snapshot():
        q=subprocess.run(query,capture_output=True,text=True,timeout=5)
        if q.returncode:raise RuntimeError(q.stderr)
        fields=[int(x.strip()) for x in q.stdout.strip().split(',')]
        return {'seconds':time.monotonic()-start,'memory_MiB':fields[1],
                'gpu_util_percent':fields[2],'memory_util_percent':fields[3]}
    start=time.monotonic();baseline=snapshot();samples=[];errors=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            try:samples.append(snapshot())
            except Exception as e:errors.append(str(e))
            stop.wait(.1)
    command=[str(root/'sensevoice/build/native/sensevoice-run'),'--engine',str(root/'models/engines/ffn_awq_bf16_fsmnfp32.engine'),
             '--plugin',str(root/'sensevoice/build/ffn_w4bf16_edge/libsensevoice_ffn_w4bf16.so'),
             '--frontend',str(root/'models/assets/frontend.json'),'--wav',str(a.wav.resolve()),
             '--endpoint','0','--language','3','--textnorm','15']
    sampler=threading.Thread(target=sample);sampler.start()
    try:
        with (a.output/'result.jsonl').open('w') as out,(a.output/'stderr.log').open('w') as err:
            begun=time.monotonic()
            done=subprocess.run(['/usr/bin/time','-v','-o',str(a.output/'time.txt'),*command],stdout=out,stderr=err,timeout=90)
            wall=time.monotonic()-begun
    finally:stop.set();sampler.join()
    if done.returncode:raise RuntimeError(f'Native invocation exited {done.returncode}')
    results=[json.loads(s) for s in (a.output/'result.jsonl').read_text().splitlines() if s.strip()]
    if len(results)!=1:raise ValueError('Expected single whole-WAV result')
    text=(a.output/'time.txt').read_text()
    def metric(name):
        m=re.search(r'^\s*'+re.escape(name)+r':\s*(.+)$',text,re.M)
        if m is None:raise ValueError(name)
        return m.group(1).strip()
    user=float(metric('User time (seconds)'));system=float(metric('System time (seconds)'))
    inference=results[0]['inference_ms']/1000
    report={'wav':str(a.wav.resolve()),'audio_seconds':duration,'command':command,
            'measurement':'single_process_cold_start_whole_WAV_not_segmented_streaming',
            'wall_seconds':wall,'cold_start_end_to_end_RTF':wall/duration,
            'runner_inference_seconds':inference,'runner_inference_RTF':inference/duration,
            'runner_inference_scope':'set shapes, device allocations/H2D, enqueue, logits D2H and sync; excludes frontend and CPU CTC decode',
            'CPU_user_seconds':user,'CPU_system_seconds':system,'average_CPU_percent_one_core_basis':100*(user+system)/wall,
            'CPU_max_RSS_MiB':float(metric('Maximum resident set size (kbytes)'))/1024,
            'GPU_baseline_MiB':baseline['memory_MiB'],
            'GPU_sampled_peak_device_MiB':max(s['memory_MiB'] for s in samples),
            'GPU_sampled_peak_device_increment_MiB':max(s['memory_MiB'] for s in samples)-baseline['memory_MiB'],
            'GPU_sampled_util_max_percent':max(s['gpu_util_percent'] for s in samples),
            'GPU_sampled_util_mean_percent':sum(s['gpu_util_percent'] for s in samples)/len(samples),
            'GPU_samples':len(samples),'GPU_sampling_errors':errors,
            'GPU_caveat':'whole GPU0 sampled roughly every 0.1s plus command overhead; smoothed utilization can miss short kernels; not exact process peak or steady-state benchmark',
            'build':'existing native binary, CMAKE_BUILD_TYPE empty, no -O2/-O3',
            'text':results[0]['text'],'token_ids':results[0]['token_ids'],
            'Jetson_measured':False}
    (a.output/'gpu_samples.json').write_text(json.dumps({'baseline':baseline,'samples':samples,'errors':errors},indent=2)+'\n')
    (a.output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('command','token_ids')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
