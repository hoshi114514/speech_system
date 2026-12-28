"""GPU explicit Turn-edge preparation pause and no-prefill final release."""
import sys,json,time,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
# Short reference budgets exercise explicit backwards compatibility, not the new default.
os.environ.setdefault('QWEN_MAX_DRAFT_TOKENS', '8')
from edge_llm import EdgeLLM, MAX_DRAFT_TOKENS
root=Path(__file__).resolve().parents[1];records=[]
# These historical reference fixtures intentionally use small output budgets.
assert MAX_DRAFT_TOKENS == 8, 'run this compatibility fixture with QWEN_MAX_DRAFT_TOKENS=8'
engine = Path(os.environ.get('EDGELLM_MODEL_DIR', root/'build/predgen100/engine-sm89'))
with EdgeLLM(engine,history=False) as m:
    # Native preparation never emits LENGTH/text_end into a supplied channel.
    text='请列出一百种动物并逐一介绍。'
    req=m._prepare(text,False,8,temperature=1.,top_p=1.,top_k=1)[0]
    channel=m._binding.StreamChannel.create();req.stream_channels=[channel]
    silent=m._runtime.prepare_candidate(req,[],3)
    assert silent.paused and channel.try_pop() is None and not channel.is_finished()
    # Full ordinary greedy reference; initial preparation performs only eight IDs.
    text='请列出一百种动物并逐一介绍。'
    expected=m.generate(text,top_k=1,temperature=1.,top_p=1.,max_new_tokens=64)
    t=time.perf_counter();prepared=m.prepare_candidate(text)
    prepare_s=time.perf_counter()-t
    assert prepared.paused and len(prepared.candidate.ids)==8
    assert m.prepared_matches(prepared,text,history=False)
    assert not m.prepared_matches(prepared,text+'！',history=False)
    metrics=m._runtime.get_last_prefill_tokens()
    t=time.perf_counter()
    with m.resume_prepared(prepared,max_new_tokens=64,commit=False) as stream:
        first=next(stream);ttft=time.perf_counter()-t
        chunks=[first]+list(stream)
    assert ''.join(c.text for c in chunks)==expected
    assert stream.result.computed_input_tokens==0 and stream.result.verified_positions==0
    assert m._runtime.get_last_prefill_tokens()==metrics
    assert sum(c.finished for c in chunks)==1
    assert not m.prepared_matches(prepared,text,history=False)
    records.append({'prepare_s':prepare_s,'resume_ttft_s':ttft,'paused':prepared.paused,
        'prepared_ids':list(prepared.candidate.ids),'written':prepared.state.written_kv,
        'reused':prepared.state.reused_input_tokens,'computed':prepared.state.computed_input_tokens,
        'resume_computed':stream.result.computed_input_tokens,'ordinary_equal':True})
    # Old candidate verification + fill TOTAL8, real chained latest ASR replacement.
    for k in (3,5):
        s=m.new_session();p1=m.prepare_candidate('你今天',history=s)
        p2=m.prepare_candidate('你今天的直播',p1,history=s,accept_top_k=k)
        assert len(p2.candidate.ids)<=8 and not s._turns
        p3=m.prepare_candidate('你今天的直播怎么样',p2,history=s,accept_top_k=k)
        assert p3.state.reused_input_tokens>=m.persona_cache_tokens
        try:list(m.resume_prepared(p2))
        except ValueError:pass
        else:raise AssertionError('superseded lease resumed')
        # Prior rejected stale attempt must not invalidate current Python lease.
        assert m.prepared_matches(p3,'你今天的直播怎么样',history=s)
        metrics=m._runtime.get_last_prefill_tokens()
        with m.resume_prepared(p3,max_new_tokens=64) as stream:chunks=list(stream)
        assert len(s._turns)==1 and m._runtime.get_last_prefill_tokens()==metrics
        records.append({'k':k,'p2_reused':p2.state.reused_input_tokens,'p2_computed':p2.state.computed_input_tokens,
            'p3_reused':p3.state.reused_input_tokens,'p3_computed':p3.state.computed_input_tokens,
            'output':stream.result.output_text,'resume_computed':stream.result.computed_input_tokens})
    # All accepted8 means prepared last ID is already in KV, saved bonus resumes.
    candidate=m.draft(text)
    constrained=m.verify_draft(text,candidate,max_new_tokens=64,commit=False).output_text
    all8=m.prepare_candidate(text,candidate)
    assert len(all8.state.accepted_ids)==8
    assert all8.state.written_kv==all8.state.prompt_tokens+8
    with m.resume_prepared(all8,max_new_tokens=64,commit=False) as stream:chunks=list(stream)
    assert ''.join(c.text for c in chunks)==constrained, (''.join(c.text for c in chunks),constrained)
    # Early EOS waits silently until final release, then emits exactly one terminal.
    eos_prompt='请计算17乘以23，只回答最终的阿拉伯数字。'
    eos=m.prepare_candidate(eos_prompt,m.draft(eos_prompt))
    assert not eos.paused and eos.candidate.ids[-1]==eos.state.eos_id, (eos.candidate.ids,eos.state.output_text)
    metrics=m._runtime.get_last_prefill_tokens()
    with m.resume_prepared(eos,commit=False) as stream:chunks=list(stream)
    assert sum(c.finished for c in chunks)==1 and m._runtime.get_last_prefill_tokens()==metrics
    # Prepared UTF8 half-piece retained, no premature replacement in final stream.
    utf=m.prepare_candidate('只回答汉字：龘。',max_draft_tokens=1)
    with m.resume_prepared(utf,max_new_tokens=16,commit=False) as stream:chunks=list(stream)
    assert ''.join(c.text for c in chunks)=='龘' and all('�' not in c.text for c in chunks)
    # Ordinary inference, reset and explicit discard invalidate state safely.
    p=m.prepare_candidate('你今天');m.generate('你好',top_k=1,max_new_tokens=16)
    try:list(m.resume_prepared(p))
    except ValueError:pass
    else:raise AssertionError('ordinary request lease not detected')
    s=m.new_session();p=m.prepare_candidate('你今天',history=s);m.reset(s)
    try:list(m.resume_prepared(p))
    except ValueError:pass
    else:raise AssertionError('reset version not detected')
    p=m.prepare_candidate('你今天');m.discard_prepared(p)
    assert not m.prepared_matches(p,'你今天')
    p=m.prepare_candidate('你今天');pre_cancel=threading.Event();pre_cancel.set()
    try:list(m.resume_prepared(p,cancel_event=pre_cancel))
    except RuntimeError:pass
    else:raise AssertionError('pre-cancel resume ignored')
    # Resume cancellation before launching leaves its valid lease available.
    assert m.prepared_matches(p,'你今天')
    s=m.new_session();p=m.prepare_candidate(text,history=s)
    stream=m.resume_prepared(p,max_new_tokens=256);next(stream);time.sleep(.3);stream.close()
    assert not s._turns
    p=m.prepare_candidate(text,history=s);cancel=threading.Event()
    stream=m.resume_prepared(p,max_new_tokens=256,cancel_event=cancel);next(stream);cancel.set();list(stream)
    assert not s._turns
    cancel=threading.Event();cancel.set()
    try:m.prepare_candidate(text,history=s,cancel_event=cancel)
    except RuntimeError:pass
    else:raise AssertionError('prepare cancellation ignored')
    # Shortened/retracted ASR prepares explicitly, not on CPU match queries.
    p=m.prepare_candidate('你今天的直播怎么样')
    p=m.prepare_candidate('你明天',p)
    assert p.state.reused_input_tokens>=m.persona_cache_tokens
    # Zero-acceptance candidate still fills only the total-eight response budget.
    unrelated=m.draft('请计算17乘以23，只回答最终的阿拉伯数字。')
    zero=m.prepare_candidate('只回答你好。',unrelated)
    assert not zero.state.accepted_ids and len(zero.candidate.ids)<=8
    # Cancellation during a cold persona preparation cannot publish a valid handle.
    m._runtime.invalidate_active_cache()
    cancelled=threading.Event();timer=threading.Timer(.01,cancelled.set);timer.start()
    try:
        try:m.prepare_candidate(text,cancel_event=cancelled)
        except RuntimeError:pass
        else:raise AssertionError('inflight prepare cancellation ignored')
    finally:timer.join()
    assert '391' in m.generate('请计算17乘以23，只回答最终的阿拉伯数字。',top_k=1,max_new_tokens=32)
(root/'build/predgen100/prepare-correctness.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(records,ensure_ascii=False),flush=True)
