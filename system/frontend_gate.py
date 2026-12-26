"""System-side VAD/TurnSense and event-triggered ASR scheduling."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import sysconfig
import threading
import sys


class PCMFrames:
    def __init__(self): self.carry = b''
    def feed(self, pcm):
        import numpy as np
        if not isinstance(pcm, bytes) or len(pcm) % 2: raise ValueError('Expected PCM16LE')
        self.carry += pcm
        while len(self.carry) >= 1024:
            raw, self.carry = self.carry[:1024], self.carry[1024:]
            yield raw, np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0


def native_frontend(models=None, binding_dir=None, threads=1):
    root = Path(__file__).resolve().parent.parent
    models = Path(models or os.environ.get('FRONTEND_MODEL_DIR', root / 'models/frontend')).expanduser().resolve()
    directory = Path(binding_dir or os.environ.get('FRONTEND_BINDING_DIR', root / 'fromtend/build')).expanduser().resolve()
    path = directory / ('_frontend' + sysconfig.get_config_var('EXT_SUFFIX'))
    if not path.is_file(): raise ImportError(f'Frontend binding missing: {path}')
    module = sys.modules.get('_frontend')
    if module is not None and Path(module.__file__).resolve() != path:
        raise ImportError('A different frontend binding is already loaded')
    if module is None:
        spec = importlib.util.spec_from_file_location('_frontend', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules['_frontend'] = module
        try: spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop('_frontend', None)
            raise
    return module.Silero(str(models/'silero_vad.onnx'), threads), module.TurnSense(str(models/'turnsense_int8.onnx'), str(models/'am.mvn'), threads)


class Drafts:
    def __init__(self, model, on_event=lambda event: None):
        self.model=model; self.on_event=on_event; self.session=model.new_session()
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='frontend-qwen')
        self.lock=threading.Lock(); self.pending=self.worker=self.prepared=self.candidate=self.turn=None
        self.stop=threading.Event(); self.error=None; self.eligible=False
    def cancel(self):
        with self.lock:
            self.stop.set(); self.pending=None; self.eligible=False
    def new_turn(self,uid):
        self.cancel()
        with self.lock: self.turn=uid; self.prepared=self.candidate=None; self.error=None
    def prepare(self,key,text):
        with self.lock:
            self.pending=(key,text); self.eligible=True
            if self.worker is None or self.worker.done(): self.worker=self.pool.submit(self._drain)
    def _drain(self):
        while True:
            with self.lock:
                request,self.pending=self.pending,None
                if request is None: self.worker=None; return
                key,text=request; uid,candidate=self.turn,self.candidate; stop=self.stop=threading.Event()
            try:
                self.on_event({'event':'prepare_started','utterance':uid,'version':key[1],'text':text,'has_candidate':candidate is not None})
                prepared=self.model.prepare_candidate(text,candidate,history=self.session,max_draft_tokens=8,accept_top_k=3,cancel_event=stop)
                self.on_event({'event':'prepare_finished','utterance':uid,'version':key[1],'text':text})
                with self.lock:
                    if uid==self.turn: self.prepared,self.candidate=prepared,prepared.candidate
            except Exception as exc:
                self.on_event({'event':'prepare_failed','utterance':uid,'version':key[1],'cancelled':stop.is_set(),'error':str(exc)})
                with self.lock:
                    if uid==self.turn and not stop.is_set(): self.error=exc
    def require_candidate(self,key):
        with self.lock: prepared=self.prepared; valid=self.eligible and self.turn==key[0] and self.error is None
        return bool(valid and prepared is not None and self.model.prepared_matches(prepared,prepared.text,history=self.session))
    def resume(self,key,stop):
        if not self.require_candidate(key): raise RuntimeError('Prepared candidate missing/stale')
        with self.lock: prepared=self.prepared
        stream=self.model.resume_prepared(prepared,commit=True,cancel_event=stop,max_new_tokens=64); terminal=False
        try:
            for chunk in stream:
                if stop.is_set(): return
                terminal=chunk.finished and chunk.reason.name=='END_ID'; yield chunk
            result=stream.result
            if not terminal or result is None or result.cancelled or stop.is_set(): raise RuntimeError('Qwen resume incomplete')
            with self.lock:
                if self.turn==key[0]: self.prepared=self.candidate=None; self.eligible=False
        finally: stream.close()
    async def close(self):
        self.cancel(); await asyncio.to_thread(self.pool.shutdown,wait=True,cancel_futures=True)


class Gate:
    """Two explicit ASR snapshots: semantic edge and one 200ms silence fallback."""
    def __init__(self,vad,turn,asr,drafts,*,silence_ms=300,fallback_ms=200,interval_ms=100,preroll_ms=200,on_event=lambda e:None):
        self.vad,self.turn,self.asr,self.drafts=vad,turn,asr,drafts
        self.silence=round(silence_ms*16); self.fallback=round(fallback_ms*16); self.interval=round(interval_ms*16); self.preroll=max(1024,round(preroll_ms*32))
        self.on_event=on_event; self.on_invalidate=lambda:None; self.position=self.next_turn=self.uid=self.version=0
        self.active=self.ended=self.released=self.complete=self.task_open=False; self.pause=None; self.history=b''
        self.text=''; self.task_samples=0; self.snapshot_samples=0; self.fallback_done=False; self.semantic_key=None
    @property
    def key(self): return self.uid,self.version,self.text
    def results(self,events,source):
        changed=False
        for e in events:
            if str(e.get('task_id',''))!=str(self.uid): self.on_event({'event':'asr_stale_event','utterance':self.uid,'task_id':e.get('task_id')}); continue
            text=e['text'].strip()
            if text!=self.text:
                self.text=text; self.version+=1; changed=True
                self.on_event({'event':'asr_revision','utterance':self.uid,'version':self.version,'source':source,'text':text})
        return changed
    async def accept_task(self,pcm):
        if not self.task_open or not pcm:return
        remaining=28000*16-self.task_samples; pcm=pcm[:remaining*2]
        if pcm:
            await asyncio.to_thread(self.asr.accept,pcm,task_id=self.uid); self.task_samples+=len(pcm)//2
        if self.task_samples>=28000*16:
            await asyncio.to_thread(self.asr.finish,task_id=self.uid); self.task_open=False
            self.on_event({'event':'asr_task_limit','utterance':self.uid})
    async def snapshot(self,source):
        if not self.task_open:return False
        end=self.task_samples
        if end<=self.snapshot_samples:return False
        events=await asyncio.to_thread(self.asr.recognize_snapshot,self.uid)
        changed=self.results(events,source); self.snapshot_samples=end
        self.on_event({'event':'asr_snapshot','utterance':self.uid,'source':source,'sample_end':end,'text_changed':changed,'text':self.text})
        # The same latest hypothesis must not trigger duplicate draft work.
        if self.complete and self.text and self.prepared_text!=self.text:
            self.semantic_key=self.key
            self.drafts.prepare(self.key,self.text)
            self.prepared_text=self.text
        return changed
    async def classify(self):
        import numpy as np
        probs=await asyncio.to_thread(self.turn.predict,np.frombuffer(self.history,dtype='<i2').astype(np.float32)/32768.0)
        complete=int(np.argmax(probs))==0 and probs[0]>=.7; rising=complete and not self.complete; self.complete=complete
        self.on_event({'event':'turn_result','utterance':self.uid,'version':self.version,'ended':self.ended,'probabilities':list(map(float,probs))})
        if not complete:self.semantic_key=None
        elif rising:
            await self.snapshot('turn_complete')
    async def feed(self,raw,frame):
        self.position+=512
        self.history=(self.history+raw)[-256000:]
        probability=await asyncio.to_thread(self.vad.process,frame)
        if probability>=.5:
            if not self.active or self.released:
                uid=self.uid+1
                await asyncio.to_thread(self.asr.start_task,uid)
                self.uid=uid; self.task_open=True; self.task_samples=0; self.snapshot_samples=0
                self.prepared_text=None; self.drafts.new_turn(uid); self.version=0; self.text=''
                self.active,self.released,self.ended=True,False,False
                self.history=self.history[-self.preroll:]
                await self.accept_task(self.history)
                raw=b''; self.next_turn=self.position
            elif self.ended or self.pause is not None:
                self.ended=False; self.fallback_done=False; self.next_turn=self.position
            self.pause=None
        # Buffer this frame before any snapshot: each trigger recognizes the newest prefix.
        if self.active and not self.released and raw: await self.accept_task(raw)
        if self.active and not self.ended and not self.released and probability<.35:
            if self.pause is None:self.pause=self.position
            elapsed=self.position-self.pause
            if not self.fallback_done and elapsed>=self.fallback:
                self.fallback_done=True
                await self.snapshot('silence_200ms')
            if elapsed>=self.silence:
                self.ended=True
                self.on_event({'event':'vad_end','utterance':self.uid,'audio_s':self.position/16000,'text':self.text,'turn_complete':self.complete})
                if self.text and self.complete and self.prepared_text:
                    self.semantic_key=self.key; self.released=True
                    self.on_event({'event':'release','utterance':self.uid,'version':self.version,'text':self.text})
                    return self.key
                return None
        if self.active and not self.ended and not self.released and self.position>=self.next_turn:
            await self.classify(); self.next_turn=self.position+self.interval
        return None


async def run_frontend(source,gate,respond):
    frames=PCMFrames(); response=None; tasks=set(); gate.on_invalidate=lambda: None
    async def reply(key,previous):
        if previous is not None:await asyncio.gather(previous,return_exceptions=True)
        if gate.released and gate.key==key and gate.semantic_key==key:
            if not await asyncio.get_running_loop().run_in_executor(gate.drafts.pool,gate.drafts.require_candidate,key):
                gate.released=False; gate.on_event({'event':'release_skip','reason':'candidate_unready_or_stale','utterance':key[0]}); return
            await respond(key)
    try:
        async for pcm in source:
            for raw,frame in frames.feed(pcm):
                for task in tuple(tasks):
                    if task.done():tasks.remove(task); task.result()
                key=await gate.feed(raw,frame)
                if key is not None:
                    response=asyncio.create_task(reply(key,response)); tasks.add(response)
        if frames.carry and gate.task_open:await gate.accept_task(frames.carry)
        if response is not None: await asyncio.gather(response)
    finally:
        for task in tasks:task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        if gate.task_open: await asyncio.to_thread(gate.asr.reset,task_id=gate.uid)
        await gate.drafts.close()
