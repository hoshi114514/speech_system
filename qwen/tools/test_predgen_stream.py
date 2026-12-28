"""GPU streaming verifier: native accepted-prefix delta before AR completion."""
import sys,json,time,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
# Short reference budgets exercise explicit backwards compatibility, not the new default.
os.environ.setdefault('QWEN_MAX_DRAFT_TOKENS', '8')
from edge_llm import EdgeLLM, MAX_DRAFT_TOKENS
root=Path(__file__).resolve().parents[1]
records=[]
# These historical reference fixtures intentionally use small output budgets.
assert MAX_DRAFT_TOKENS == 8, 'run this compatibility fixture with QWEN_MAX_DRAFT_TOKENS=8'
engine = Path(os.environ.get('EDGELLM_MODEL_DIR', root/'build/predgen100/engine-sm89'))
with EdgeLLM(engine,history=False) as m:
    for k in (3,5):
        candidate=m.draft('你今天')
        expected=m.verify_draft('你今天的直播',candidate,accept_top_k=k,commit=False)
        start=time.perf_counter()
        with m.stream_verify_draft('你今天的直播',candidate,accept_top_k=k,commit=False) as stream:
            first=next(stream)
            first_time=time.perf_counter()-start
            assert not first.finished and first.text==expected.accepted_text
            assert list(first.token_ids)==list(expected.accepted_ids)
            chunks=[first]+list(stream)
        assert stream.result is not None
        assert ''.join(c.text for c in chunks)==expected.output_text
        assert sum(c.finished for c in chunks)==1
        assert [x for c in chunks for x in c.token_ids]==list(expected.output_ids)
        for c in chunks:c.text.encode('utf8',errors='strict')
        records.append({'k':k,'first':first.text,'first_seconds':first_time,
            'total_seconds':time.perf_counter()-start,'chunks':len(chunks),
            'accepted':stream.result.accepted_ids,'reused':stream.result.reused_input_tokens})
    # Find a real greedy draft ending in an incomplete UTF8 byte piece; then
    # verify the same prompt so the boundary is genuinely accepted, not mocked.
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(engine/'tokenizer.json'))
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs[:];extra=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+extra);extra+=1
    inverse={chr(c):b for b,c in zip(bs,cs)}
    tested_split=False
    for prompt in ('只输出三个笑哭表情😂😂😂','只回答汉字：龘。','只回答一个字：𠮷。','只输出：🥰。','只输出：氵。'):
        draft=m.draft(prompt)
        raw=b''
        for i,token_id in enumerate(draft.ids):
            token=tok.id_to_token(token_id)
            if token.startswith('<|'):continue
            raw+=bytes(inverse[c] for c in token)
            try:raw.decode('utf8')
            except UnicodeDecodeError:
                partial=m.draft(prompt,max_draft_tokens=i+1)
                reference=m.verify_draft(prompt,partial,max_new_tokens=32,commit=False)
                if list(reference.accepted_ids)!=list(partial.ids):continue
                with m.stream_verify_draft(prompt,partial,max_new_tokens=32,commit=False) as streamed:
                    pieces=list(streamed)
                combined=''.join(c.text for c in pieces)
                assert combined==reference.output_text and '�' not in combined
                assert all(c.text.encode('utf8').decode('utf8')==c.text for c in pieces)
                records.append({'partial_utf8_prompt':prompt,'accepted_ids':list(partial.ids),'output':combined})
                tested_split=True
                break
        if tested_split:break
    assert tested_split,'No real target partial-byte boundary found'
    # Zero-acceptance case: candidate from unrelated prompt is never leaked.
    unrelated=m.draft('只回答391。')
    zero=m.verify_draft('只回答你好。',unrelated,commit=False)
    assert not zero.accepted_ids
    with m.stream_verify_draft('只回答你好。',unrelated,commit=False) as stream:
        chunks=list(stream)
    assert ''.join(c.text for c in chunks)==zero.output_text
    # Observe the channel while the native call is still executing, proving
    # accepted-prefix delivery is not post-hoc splitting of a complete result.
    candidate=m.draft('请列出一百种动物并逐一介绍。')
    request=m._prepare('请列出一百种动物并逐一介绍。',False,256,
        temperature=1.,top_p=1.,top_k=1)[0]
    channel=m._binding.StreamChannel.create();request.stream_channels=[channel]
    completed=threading.Event();native_results=[]
    def run_native():
        try:native_results.append(m._runtime.verify_draft(request,list(candidate.ids),3,[],False,True))
        finally:completed.set()
    worker=threading.Thread(target=run_native);worker.start()
    first=channel.wait_pop(5000)
    assert first is not None and not first.finished and first.text
    assert not completed.is_set(),'Accepted prefix was not observable before native completion'
    channel.cancel();worker.join(timeout=10);assert not worker.is_alive()
    records.append({'accepted_before_native_completion':True,'first':first.text})
    s=m.new_session(); candidate=m.draft('只回答你好。',history=s)
    with m.stream_verify_draft('只回答你好。',candidate,history=s) as stream:
        chunks=list(stream)
    assert len(s._turns)==1 and sum(c.finished for c in chunks)==1
    assert stream.result.next_candidate is not None
    # Early close, including bounded producer queue, must not commit or deadlock.
    s=m.new_session(); candidate=m.draft('请列出一百种动物并逐一介绍。',history=s)
    stream=m.stream_verify_draft('请列出一百种动物并逐一介绍。',candidate,history=s,max_new_tokens=256)
    next(stream);time.sleep(.4);stream.close()
    assert not s._turns
    cancelled=threading.Event()
    stream=m.stream_verify_draft('请列出一百种动物并逐一介绍。',candidate,history=s,max_new_tokens=256,cancel_event=cancelled)
    next(stream);cancelled.set();list(stream)
    assert not s._turns
    assert '391' in m.generate('请计算17乘以23，只回答最终的阿拉伯数字。',top_k=1,max_new_tokens=32)
(root/'build/predgen100/stream-correctness.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(records,ensure_ascii=False),flush=True)
