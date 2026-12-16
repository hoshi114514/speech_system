#!/usr/bin/env python3
"""Persistent loopback native TTS; no Torch and no engine construction per utterance."""
import asyncio, contextlib, json, os, signal, tempfile, shutil, time, wave
from pathlib import Path
from datetime import datetime
import websockets


def debug_message(direction, payload, peer=None):
    """Wall-clock transport logs; never print the raw PCM byte stream."""
    stamp = datetime.now().astimezone().isoformat(timespec='milliseconds')
    if isinstance(payload, str):
        # Keep each log on one line, including malformed incoming JSON.
        try:
            content = json.loads(payload)
        except (ValueError, UnicodeError):
            content = {'raw_text': payload}
    else:
        content = {'type': 'binary_pcm', 'bytes': len(payload)}
    print(json.dumps({'time': stamp, 'direction': direction,
                      'peer': str(peer), 'message': content},
                     ensure_ascii=True), flush=True)


class DebugWebSocket:
    """Log receipt immediately and successful send completion on the same socket."""
    def __init__(self, ws):
        self.ws = ws

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            payload = await self.ws.recv()
        except websockets.ConnectionClosedOK:
            raise StopAsyncIteration
        debug_message('receive', payload, self.ws.remote_address)
        return payload

    async def send(self, payload):
        await self.ws.send(payload)
        debug_message('send', payload, self.ws.remote_address)

    async def close(self, *args, **kwargs):
        return await self.ws.close(*args, **kwargs)

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
CONFIG=Path(os.environ.get('COSYVOICE_CONFIG', ROOT/'config/runtime.json')).resolve()
from runtime_config import check_config

class Service:
    def __init__(self):
        self.current=None; self.generation=0; self.procs={}; self.waiters={}; self.health={}; self.tasks=[]; self.healthy=True; self.command_locks={w:asyncio.Lock() for w in ("llm","acoustic")}; self.llm_credit=asyncio.Event(); self.llm_credit.set()
        self.root=Path(tempfile.mkdtemp(prefix='persistent-',dir=ROOT/'tmp'))
    async def command(self,worker,j):
        # Only one data command may await native dequeue; leave room for cancel.
        data=worker=='llm' and j['op'] in ('text_delta','token_delta','text_end')
        if data:
            await asyncio.wait_for(self.llm_credit.wait(),180)
            self.llm_credit.clear()
        async with self.command_locks[worker]:
            p=self.procs[worker]
            p.stdin.write((json.dumps(j,ensure_ascii=False)+'\n').encode())
            await asyncio.wait_for(p.stdin.drain(),5)
    async def ack(self,w,kind,g):
        key=(w,kind,g); f=self.waiters.setdefault(key,asyncio.get_running_loop().create_future())
        try:return await asyncio.wait_for(asyncio.shield(f),30)
        finally:self.waiters.pop(key,None)
    async def pump(self,w):
        try:
            p=self.procs[w]
            while raw:=await p.stdout.readline():
                j=json.loads(raw);kind=j['type'];g=j['generation']
                if w=='llm' and kind=='input_credit':self.llm_credit.set();continue
                if kind in ('global_ready','ready','cancelled','done'):
                    key=(w,kind,g);f=self.waiters.setdefault(key,asyncio.get_running_loop().create_future())
                    if not f.done():f.set_result(j)
                if kind=='global_ready':self.health[w]=j
                r=self.current
                if not r or g!=r.g or r.stop.is_set():continue
                if w=='llm' and kind=='speech_token':
                    await self.command('acoustic',{'op':'tokens','generation':g,'tokens':[j['id']]})
                elif w=='llm' and kind=='done':await self.command('acoustic',{'op':'text_end','generation':g})
                elif kind=='pcm_chunk':await r.deliver(j)
                elif kind=='error':r.abort('error',j.get('message','native error'))
            raise RuntimeError(w+' exited '+str(await p.wait()))
        except asyncio.CancelledError:raise
        except Exception as e:
            self.healthy=False
            print(json.dumps({'health':'failed','message':str(e),'cold_recovery_required':True}),flush=True)
            if self.current:self.current.abort('error',str(e))
            for f in self.waiters.values():
                if not f.done():f.set_exception(RuntimeError(str(e)))
    async def startup(self):
        start=time.monotonic()
        for w,exe,args in [('acoustic','acoustic',[str(self.root/'warmup'),str(CONFIG),str(REPO)]),('llm','duplex',[str(CONFIG),str(REPO)])]:
            err=(self.root/(w+'.log')).open('wb')
            self.procs[w]=await asyncio.create_subprocess_exec(str(ROOT/'build'/'bin'/exe),*args,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=err,env=os.environ.copy(),limit=262144)
            err.close();self.tasks.append(asyncio.create_task(self.pump(w)))
        await asyncio.gather(*(self.ack(w,'global_ready',0) for w in self.procs))
        self.startup_ms=(time.monotonic()-start)*1000
        print(json.dumps({'global_ready':True,'startup_ms':self.startup_ms,'workers':self.health}),flush=True)
    async def close(self):
        for p in self.procs.values():
            if p.returncode is None:p.terminate()
        for p in self.procs.values():
            try:await asyncio.wait_for(p.wait(),5)
            except asyncio.TimeoutError:p.kill();await p.wait()
        for t in self.tasks:t.cancel()
        await asyncio.gather(*self.tasks,return_exceptions=True)
        shutil.rmtree(self.root)
    async def handle(self,ws,path):
        ws=DebugWebSocket(ws)
        if path!='/tts':await ws.close(1008,'Use /tts');return
        r=None
        try:
            async for raw in ws:
                try:
                    if not isinstance(raw,str):raise ValueError('JSON text required')
                    j=json.loads(raw)
                    if not isinstance(j,dict) or not isinstance(j.get('op'),str):raise ValueError('Object and string op required')
                    op=j['op'];fields={'start':{'op','request_id'},'text_delta':{'op','text'},'token_delta':{'op','tokens'},'text_end':{'op'},'cancel':{'op'}}
                    if op not in fields or set(j)-fields[op]:raise ValueError('Unknown op/fields')
                    if op=='start':
                        rid=j.get('request_id')
                        if rid is not None and (not isinstance(rid,str) or len(rid)>128):raise ValueError('Invalid request_id')
                        if self.current:await ws.send(json.dumps({'type':'error','code':'busy','request_id':rid}));continue
                        if not self.healthy:await ws.send(json.dumps({'type':'error','code':'unhealthy','cold_recovery_required':True}));continue
                        self.llm_credit.set();self.generation+=1;r=Request(self,ws,rid,self.generation);self.current=r;r.task=asyncio.create_task(r.run())
                    elif not r or r.task.done():raise ValueError('Send start first')
                    elif op=='cancel':r.abort('cancelled','Client cancelled')
                    else:r.accept(j)
                except (ValueError,UnicodeError) as e:
                    if r and not r.task.done():r.abort('error',str(e))
                    else:await ws.send(json.dumps({'type':'error','code':'invalid_input','message':str(e)}))
        except websockets.ConnectionClosed:pass
        finally:
            if r and not r.task.done():r.abort('cancelled','Disconnected');await r.task

class Request:
    def __init__(self,s,ws,rid,g):
        self.s=s;self.ws=ws;self.rid=rid;self.g=g;self.stop=asyncio.Event();self.input=asyncio.Queue(4097);self.audio=asyncio.Queue(8)
        self.terminal=None;self.ready=False;self.ended=False;self.route=None;self.units=0;self.seq=0;self.samples=0;self.directory=Path(tempfile.mkdtemp(prefix='utterance-',dir=s.root));self.last=time.monotonic()
    def abort(self,kind,msg):
        if not self.terminal:self.terminal=(kind,msg);self.stop.set()
    async def emit(self,j):
        j['request_id']=self.rid;j['generation']=self.g
        await asyncio.wait_for(self.ws.send(json.dumps(j)),5)
    def accept(self,j):
        if self.stop.is_set():return
        if not self.ready:raise ValueError('Wait for ready')
        if self.ended:raise ValueError('Input already ended')
        op=j['op']
        if op=='text_delta':
            v=j.get('text')
            if not isinstance(v,str) or not 1<=len(v)<=2048 or any(ord(c)<32 and c not in '\n\t\r' for c in v):raise ValueError('Invalid text')
            v.encode('utf-8');n=len(v)
        elif op=='token_delta':
            v=j.get('tokens')
            if not isinstance(v,list) or not 1<=len(v)<=512 or any(type(x) is not int or not 0<=x<151643 for x in v):raise ValueError('Invalid original text token IDs')
            n=len(v)
        else:
            if not self.units:raise ValueError('Empty utterance')
            self.ended=True;n=0
        if n:
            if self.route and self.route!=op:raise ValueError('Cannot mix text/token routes')
            self.route=op;self.units+=n
            if self.units>4096:raise ValueError('Utterance capacity exceeded')
        if self.input.full():raise ValueError('Input queue full')
        self.last=time.monotonic();self.input.put_nowait(j)
    async def writer(self):
        while not self.stop.is_set():
            j=await self.input.get();j['generation']=self.g;await self.s.command('llm',j)
    async def deliver(self,j):
        put=asyncio.create_task(self.audio.put(j));stop=asyncio.create_task(self.stop.wait())
        try:await asyncio.wait_for(asyncio.wait([put,stop],return_when=asyncio.FIRST_COMPLETED),5)
        finally:
            put.cancel();stop.cancel();await asyncio.gather(put,stop,return_exceptions=True)
    async def sender(self):
        while True:
            j=await self.audio.get()
            if self.stop.is_set():continue
            if j['index']!=self.seq or j['sample_start']!=self.samples:raise RuntimeError('PCM sequence mismatch')
            path=self.directory/('chunk_%d.wav'%self.seq)
            with wave.open(str(path),'rb') as f:
                if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())!=(1,2,24000,j['samples']):raise RuntimeError('WAV mismatch')
                pcm=f.readframes(f.getnframes())
            await self.emit({'type':'audio','seq':self.seq,'sample_start':self.samples,'samples':j['samples'],'bytes':len(pcm),'sample_rate':24000,'channels':1,'format':'pcm_s16le','final':j['final']})
            await asyncio.wait_for(self.ws.send(pcm),5)
            self.seq+=1;self.samples+=j['samples'];self.audio.task_done()
            # Chunk file adapter, explicitly not zero copy.
            path.unlink();path.with_suffix('.f32').unlink()
    async def watchdog(self):
        start=time.monotonic()
        while True:
            await asyncio.sleep(.25)
            if time.monotonic()-start>180 or (not self.ended and time.monotonic()-self.last>30):raise RuntimeError('Request timeout')
    async def run(self):
        begun=time.monotonic();tasks=[];summary=None
        try:
            await asyncio.gather(*(self.s.command(w,{'op':'session_start','generation':self.g,'directory':str(self.directory)}) for w in self.s.procs))
            reset_states=await asyncio.gather(*(self.s.ack(w,'ready',self.g) for w in self.s.procs))
            for w,state in zip(self.s.procs,reset_states):
                if state.get('engine_loads')!=self.s.health[w]['engine_loads']:raise RuntimeError('Unexpected engine reload')
            self.reset_states=reset_states
            if not self.stop.is_set():
                self.ready=True;await self.emit({'type':'ready','startup_ms':(time.monotonic()-begun)*1000,'global_startup_ms':self.s.startup_ms,'workers':self.s.health,'reset_states':self.reset_states,'cold_start_per_request':False,'transport':'native_chunk_wav_file_adapter','sample_rate':24000,'channels':1,'format':'pcm_s16le'})
            writer=asyncio.create_task(self.writer());sender=asyncio.create_task(self.sender());guard=asyncio.create_task(self.watchdog());stop=asyncio.create_task(self.stop.wait());done=asyncio.create_task(self.s.ack('acoustic','done',self.g));tasks=[writer,sender,guard,stop,done]
            finished,_=await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
            if stop not in finished:
                for t in finished:t.result()
                summary=done.result()
                await asyncio.wait_for(self.audio.join(),10)
                if self.samples!=summary['samples'] or self.samples!=summary['generated_tokens']*960:raise RuntimeError('Final sample/token mismatch')
        except Exception as e:self.abort('error',str(e))
        finally:
            self.stop.set()
            for t in tasks:t.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            try:
                # Always quiesce both owners before releasing admission. Never kill on normal cancel.
                await asyncio.gather(*(self.s.command(w,{'op':'cancel','generation':self.g}) for w in self.s.procs))
                await asyncio.gather(*(self.s.ack(w,'cancelled',self.g) for w in self.s.procs))
            except Exception as e:self.s.healthy=False;self.terminal=('error','Worker unhealthy: '+str(e))
            # Remove abandoned completion futures as well; history is bounded per request.
            for k in list(self.s.waiters):
                if k[2]==self.g:self.s.waiters.pop(k).cancel()
            shutil.rmtree(self.directory);self.s.current=None
        with contextlib.suppress(Exception):
            if self.terminal:await self.emit({'type':self.terminal[0],'message':self.terminal[1],'samples':self.samples,'partial_audio':self.samples>0})
            else:await self.emit({'type':'done','samples':self.samples,'chunks':self.seq,'generated_tokens':summary['generated_tokens'],'complete':True})

async def main():
    check_config(CONFIG)
    (ROOT/'tmp').mkdir(exist_ok=True,mode=0o700);s=Service();stop=asyncio.Event();loop=asyncio.get_running_loop()
    for sig in (signal.SIGTERM,signal.SIGINT):loop.add_signal_handler(sig,stop.set)
    try:
        await s.startup()
        async with websockets.serve(s.handle,'127.0.0.1',int(os.environ.get('TTS_PORT','8767')),max_size=65536,max_queue=8,write_limit=65536,close_timeout=2):
            print('Listening ws://127.0.0.1:'+os.environ.get('TTS_PORT','8767')+'/tts',flush=True);await stop.wait()
    finally:await s.close()
if __name__=='__main__':
    import sys
    if '--check-config' in sys.argv: print(json.dumps(check_config(CONFIG),indent=2))
    else: asyncio.run(main())
