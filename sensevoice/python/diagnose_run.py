"""Run serial compiler experiments with bounded subprocess timeouts.

Only subprocesses created by this runner can be terminated on timeout. It
never signals pre-existing jobs; each case writes explicit built/failed/timeout.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graphs',type=Path,required=True)
    p.add_argument('--cases',required=True,help='Comma-separated ONNX stems')
    p.add_argument('--plugin',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timeout',type=int,default=75)
    p.add_argument('--fixed-frames',type=int)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use new result directory')
    if args.timeout<1:raise ValueError('Positive timeout required')
    args.output.mkdir(parents=True)
    script=Path(__file__).with_name('diagnose_build_case.py');results=[]
    for case in args.cases.split(','):
        if Path(case).name!=case or case in ('','.','..'):raise ValueError('Bad case name')
        result_path=args.output/(case+'.json')
        cmd=[sys.executable,str(script),'--onnx',str((args.graphs/(case+'.onnx')).resolve()),
             '--plugin',str(args.plugin.resolve()),'--output',str(result_path.resolve())]
        if args.fixed_frames:cmd+=['--fixed-frames',str(args.fixed_frames)]
        start=time.monotonic()
        with (args.output/(case+'.log')).open('w') as log:
            try:
                done=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
                status='exited';code=done.returncode
            except subprocess.TimeoutExpired:
                # subprocess.run kills and waits for its OWN child on timeout.
                status='timeout';code=None
        r=json.loads(result_path.read_text()) if result_path.exists() else {}
        row={'case':case,'wall_seconds':time.monotonic()-start,'status':status,'returncode':code,**r}
        if status=='timeout':row['status']='timeout'
        elif code!=0:row['status']='failed'
        results.append(row)
        (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps(row),flush=True)


if __name__=='__main__':main()
