#!/usr/bin/env python3
"""Two completed requests, cancellation after PCM, reuse; no playback."""
import asyncio,json
import test_protocol as t
async def main():
    await t.normal('warm-text',fixture=True)
    await t.normal('warm-original-ids',route='token')
    async with t.websockets.connect(t.URI) as w:
        await t.start(w,'cancel-after-pcm')
        await t.send(w,'text_delta',text='你好，今天天气很好。我们一起出去散步吧。')
        j=await t.receive_audio(w,'cancel-after-pcm',cancel=True)
        assert j['type']=='cancelled',j
        t.report['cancel']=j
    await t.normal('reuse-after-cancel')
    t.report['workers']=t.identity;t.report['passed']=True
    (t.RESULTS/'smoke.json').write_text(json.dumps(t.report,ensure_ascii=False,indent=2))
    print(json.dumps(t.report,ensure_ascii=False,indent=2))
if __name__=='__main__':asyncio.run(main())
