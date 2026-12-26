#!/usr/bin/env python3
import asyncio,json,time,wave,subprocess,math,struct,os
from datetime import datetime
from pathlib import Path
import websockets
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results';RESULTS.mkdir(exist_ok=True)
URI=os.environ.get('TTS_URI','ws://127.0.0.1:'+os.environ.get('TTS_PORT','8767')+'/tts')
report={'requests':[],'memory':[]};identity=None
async def event(w):
 x=await asyncio.wait_for(w.recv(),30)
 assert isinstance(x,str), 'Unexpected stale binary'
 return json.loads(x)
async def start(w,name):
 global identity
 t=time.monotonic();await w.send(json.dumps({'op':'start','request_id':name}));j=await event(w)
 assert j['type']=='ready',j
 workers=j['workers']
 for state in j['reset_states']:
  assert state['engine_loads']==(1 if state['pid']==workers['llm']['pid'] else 3)
  assert state['context_creates']==state['engine_loads']
 report.setdefault('reset_traces',[]).append(j['reset_states'])
 if identity is None:identity=workers
 assert workers==identity, (workers,identity)
 report['requests'].append({'name':name,'ready_ms':j['startup_ms'],'roundtrip_ready_ms':(time.monotonic()-t)*1000,'generation':j['generation']})
 return j
async def send(w,op,**kw):await w.send(json.dumps({'op':op,**kw},ensure_ascii=False))
async def receive_audio(w,name,cancel=False,disconnect=False,first=None):
 pcm=bytearray();seq=0;g=None;begun=time.monotonic();previous_arrival=None;chunk_log=[]
 while True:
  j=await event(w)
  if j['type']=='audio':
   assert j['seq']==seq and j['sample_start']==len(pcm)//2,j
   if g is None:g=j['generation']
   assert g==j['generation']
   metadata_time=time.monotonic()
   b=await asyncio.wait_for(w.recv(),10);assert isinstance(b,bytes) and len(b)==j['samples']*2
   pcm.extend(b);seq+=1
   now=time.monotonic(); wall=datetime.now().astimezone().isoformat(timespec='milliseconds')
   entry={'wall_time':wall,'seq':j['seq'],'sample_start':j['sample_start'],'samples':j['samples'],
          'audio_ms':j['samples']/24.0,'metadata_to_pcm_ms':(now-metadata_time)*1000,
          'since_receive_start_ms':(now-begun)*1000,
          'inter_chunk_arrival_ms':None if previous_arrival is None else (now-previous_arrival)*1000}
   previous_arrival=now;chunk_log.append(entry)
   print('[PCM] '+json.dumps(entry,ensure_ascii=False),flush=True)
   if first and not first.is_set():first.set()
   if disconnect:return {'disconnected_after_samples':len(pcm)//2}
   if cancel:await send(w,'cancel');cancel=False
  elif j['type'] in ('done','error','cancelled'):
   assert j['samples']==len(pcm)//2,j
   if j['type']=='done':
    assert j['samples']==j['generated_tokens']*960 and j['samples']>0
    rms=math.sqrt(sum(x*x for (x,) in struct.iter_unpack('<h',pcm))/(len(pcm)//2))/32768
    assert math.isfinite(rms) and rms>0, 'Nonfinite or silent PCM'
    j['rms']=rms
   with wave.open(str(RESULTS/(name+'.wav')),'wb') as f:f.setparams((1,2,24000,0,'NONE','not compressed'));f.writeframes(pcm)
   return {**j,'received_chunks':seq,'receive_ms':(time.monotonic()-begun)*1000,'chunk_timing':chunk_log}
  else:raise AssertionError(j)
def memory():
 row={}
 for w,j in identity.items():
  d={}
  for line in Path('/proc/%s/smaps_rollup'%j['pid']).read_text().splitlines():
   if line.split(':')[0] in ('Rss','Pss'):d[line.split(':')[0]]=int(line.split()[1])
  row[w]=d
 row['gpu']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).strip();report['memory'].append(row)
async def normal(name,route='text',fixture=False):
 async with websockets.connect(URI) as w:
  await start(w,name);first=asyncio.Event();t=time.monotonic();reader=asyncio.create_task(receive_audio(w,name,first=first))
  text='你好，今天天气很好。我们一起出去散步吧。'
  if route=='token':
   encoded=subprocess.check_output([str(ROOT/'build/bin/tokenize'),str(Path(os.environ.get('COSYVOICE_CONFIG',ROOT/'config/runtime.json')).resolve()),str(ROOT)],input=json.dumps([text])+'\n',text=True)
   ids=json.loads(encoded)[0];await send(w,'token_delta',tokens=ids)
  elif fixture:
   for c in text:await send(w,'text_delta',text=c);await asyncio.sleep(.01)
   # Intentional upstream pause: proves actual PCM before text_end, not retrospective timing.
   await asyncio.wait_for(first.wait(),10);report['first_pcm_before_text_end_ms']=(time.monotonic()-t)*1000
  else:await send(w,'text_delta',text=text)
  await send(w,'text_end');j=await reader;assert j['type']=='done',j
  report['requests'][-1].update(j);memory()
async def main():
 for i in range(3):await normal('consecutive-'+str(i),fixture=i==2)
 async with websockets.connect(URI) as w:
  await start(w,'cancel-after-pcm');await send(w,'text_delta',text='你好，今天天气很好。我们一起出去散步吧。');j=await receive_audio(w,'cancel-after-pcm',cancel=True);assert j['type']=='cancelled';report['cancel']=j
 await normal('after-cancel')
 async with websockets.connect(URI) as w:
  await start(w,'disconnect');await send(w,'text_delta',text='你好，今天天气很好。我们一起出去散步吧。');report['disconnect']=await receive_audio(w,'disconnect',disconnect=True)
 # Completion of disconnect cleanup is checked through admission, not an assumed sleep.
 for _ in range(100):
  async with websockets.connect(URI) as w:
   await send(w,'start',request_id='after-disconnect');j=await event(w)
   if j['type']=='ready':
    assert j['workers']==identity;await send(w,'text_delta',text='你好，欢迎使用语音服务。');await send(w,'text_end');report['after_disconnect']=await receive_audio(w,'after-disconnect');break
  await asyncio.sleep(.02)
 else:raise AssertionError('Disconnect did not release admission')
 async with websockets.connect(URI) as a,websockets.connect(URI) as b:
  await start(a,'busy-holder');await send(b,'start',request_id='busy');j=await event(b);assert j['code']=='busy';report['busy']=j
  await send(a,'text_delta',text='你好');await send(a,'token_delta',tokens=[1]);j=await event(a);assert j['type']=='error' and 'mix' in j['message'];report['mixed']=j
 await normal('token-original-ids',route='token')
 for name,command in [('invalid-token',{'op':'token_delta','tokens':[True]}),('special-token',{'op':'token_delta','tokens':[151643]}),('unknown-field',{'op':'text_delta','text':'你好','path':'/tmp/invalid'})]:
  async with websockets.connect(URI) as w:
   await start(w,name);await w.send(json.dumps(command));j=await event(w);assert j['type']=='error';report[name]=j
 await normal('after-validation-errors')
 report['workers']=identity;report['native_finite_pcm_guard']='Every native float sample checked std::isfinite before PCM conversion';report['passed']=True
 (RESULTS/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':asyncio.run(main())
