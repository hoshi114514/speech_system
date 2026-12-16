#!/usr/bin/env python3
import os,sys,subprocess,socket,time,json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
port=int(os.environ.get('TTS_PORT','8771'))
with socket.socket() as sock:sock.bind(('127.0.0.1',port))
env={**os.environ,'TTS_PORT':str(port)}
server=None;worker_pids=[]
try:
    with (P/'build/smoke-server.log').open('w') as log:
        server=subprocess.Popen([sys.executable,str(P/'server.py')],env=env,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+100
        while time.monotonic()<deadline:
            if server.poll() is not None:raise RuntimeError('Server exited; inspect build/smoke-server.log')
            if 'Listening ws://' in (P/'build/smoke-server.log').read_text():break
            time.sleep(.2)
        else:raise TimeoutError('Startup deadline')
        subprocess.run([sys.executable,str(P/'tools/smoke.py')],env=env,check=True,timeout=180)
        result=json.loads((P/'results/smoke.json').read_text())
        worker_pids=[x['pid'] for x in result['workers'].values()]
finally:
    if server is not None:
        server.terminate()
        try:server.wait(timeout=15)
        except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
        print('Owned server stopped:',server.pid,'exit',server.returncode)
    alive=[pid for pid in worker_pids if Path('/proc/'+str(pid)).exists()]
    print('Owned workers still alive:',alive)
    if alive:raise RuntimeError('Owned worker cleanup incomplete')
