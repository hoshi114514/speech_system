"""Consume a genuine incremental async text generator; never splits a completed answer."""
import asyncio,json
import websockets

class TTSClient:
    def __init__(self,uri='ws://127.0.0.1:8767/tts'):
        self.uri=uri;self.ws=None
    async def __aenter__(self):
        self.ws=await websockets.connect(self.uri,max_size=1048576);return self
    async def __aexit__(self,*exc):await self.ws.close()
    async def start(self,request_id):
        await self.ws.send(json.dumps({'op':'start','request_id':request_id}))
        ready=json.loads(await self.ws.recv())
        if ready['type']!='ready':raise RuntimeError(ready)
        self.generation=ready['generation'];return ready
    async def send_text(self,delta):
        await self.ws.send(json.dumps({'op':'text_delta','text':delta},ensure_ascii=False))
    async def send_tokens(self,original_ids):
        await self.ws.send(json.dumps({'op':'token_delta','tokens':original_ids}))
    async def text_end(self):await self.ws.send('{"op":"text_end"}')
    async def cancel(self):await self.ws.send('{"op":"cancel"}')
    async def audio(self):
        """Yield (metadata, PCM bytes); no speaker playback."""
        while True:
            j=json.loads(await self.ws.recv())
            if j.get('generation')!=self.generation:raise RuntimeError('Stale generation')
            if j['type']=='audio':
                pcm=await self.ws.recv()
                if not isinstance(pcm,bytes) or len(pcm)!=j['bytes']:raise RuntimeError('Invalid PCM frame')
                yield j,pcm
            elif j['type']=='done':return
            elif j['type'] in ('error','cancelled'):raise RuntimeError(j)
    async def synthesize(self,request_id,incremental_text):
        """incremental_text must yield NEW upstream text as it is generated."""
        await self.start(request_id)
        async def produce():
            async for delta in incremental_text:
                if delta:await self.send_text(delta)
            await self.text_end()
        producer=asyncio.create_task(produce())
        try:
            async for item in self.audio():
                if producer.done():producer.result()
                yield item
            await producer
        finally:
            producer.cancel();await asyncio.gather(producer,return_exceptions=True)
