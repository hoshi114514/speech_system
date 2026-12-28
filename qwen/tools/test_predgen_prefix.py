"""GPU prefix-reuse and true chained ASR verification regression."""
import sys,json,threading
from pathlib import Path
import numpy as np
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
    def request(text,budget=24,session=False):
        return m._prepare(text,session,budget,temperature=1.,top_p=1.,top_k=1)[0]
    for k in (3,5):
        s=m.new_session()
        candidate=m.draft('你今天',history=s)
        for text in ('你今天的直播','你今天的直播怎么样'):
            incoming=list(candidate.ids)
            result=m.verify_draft(text,candidate,history=s,accept_top_k=k,max_new_tokens=24,commit=False)
            assert result.reused_input_tokens>=m.persona_cache_tokens
            assert result.reused_input_tokens+result.computed_input_tokens==result.prompt_tokens+len(incoming)
            assert result.verified_positions==len(incoming)
            assert result.next_candidate.ids==tuple(result.output_ids[:MAX_DRAFT_TOKENS])
            assert not s._turns
            records.append({'k':k,'text':text,'incoming_ids':incoming,'updated_candidate_ids':list(result.next_candidate.ids),
                'ranks':result.ranks,'accepted':result.accepted_ids,'output':result.output_text,
                'reused':result.reused_input_tokens,'computed':result.computed_input_tokens,
                'positions':result.verified_positions,'verify_s':result.verification_seconds})
            # Actual chain: next candidate uses returned UPDATED response, not new AR.
            candidate=result.next_candidate
        final=m.verify_draft('你今天的直播怎么样',candidate,history=s,accept_top_k=k,max_new_tokens=64)
        assert len(s._turns)==1
    # Grow, replace and retract ASR. Each reused path compared with no-reuse same target.
    candidate=m.draft('你今天')
    for text in ('你今天的直播怎么样','你明天的直播怎么样','你明天','你','你今天的直播'):
        cached=m.verify_draft(text,candidate,max_new_tokens=24,commit=False)
        m._runtime.invalidate_active_cache()
        fresh=m.verify_draft(text,candidate,max_new_tokens=24,commit=False)
        a=np.asarray(cached.logits).reshape(-1,cached.vocab_size)
        b=np.asarray(fresh.logits).reshape(-1,fresh.vocab_size)
        assert cached.top_ids==fresh.top_ids
        assert cached.ranks==fresh.ranks,(text,cached.ranks,fresh.ranks)
        assert cached.accepted_ids==fresh.accepted_ids
        assert cached.output_ids==fresh.output_ids
        diff=float(np.max(np.abs(a-b)))
        assert diff<.3,(text,diff)
        records.append({'rewrite':text,'reused':cached.reused_input_tokens,'computed':cached.computed_input_tokens,
            'no_reuse':fresh.reused_input_tokens,'max_logit_diff':diff,'continuation_equal':True})
        candidate=cached.next_candidate
    # Failure invalidates native active metadata; later execution must match fresh.
    bad=request('你好')
    try:m._runtime.verify_draft(bad,[-1],3)
    except RuntimeError:pass
    else:raise AssertionError('invalid candidate accepted')
    recovered=m.verify_draft('你今天',candidate,max_new_tokens=24,commit=False)
    assert recovered.reused_input_tokens==0
    m._runtime.invalidate_active_cache()
    fresh=m.verify_draft('你今天',candidate,max_new_tokens=24,commit=False)
    assert recovered.output_ids==fresh.output_ids
    # Cancellation on prefix-reusing short prefill/AR, no speculative adoption.
    s=m.new_session(); candidate=m.draft('请列出一百种动物并逐一介绍。',history=s)
    event=threading.Event(); timer=threading.Timer(.015,event.set);timer.start()
    try:r=m.verify_draft('请列出一百种动物并逐一详细介绍。',candidate,history=s,max_new_tokens=256,cancel_event=event)
    finally:timer.join()
    assert r.cancelled and r.next_candidate is None and not s._turns
    after_cancel=m.verify_draft('请列出一百种动物并逐一详细介绍。',candidate,history=s,max_new_tokens=24,commit=False)
    m._runtime.invalidate_active_cache()
    fresh_cancel=m.verify_draft('请列出一百种动物并逐一详细介绍。',candidate,history=s,max_new_tokens=24,commit=False)
    assert after_cancel.output_ids==fresh_cancel.output_ids
    # One candidate on identical prompt computes prompt[-1]+candidate (two tokens),
    # so it cannot collide with the single-token decode CUDA Graph signature.
    one=m.draft('只回答你好。',max_draft_tokens=1)
    identical=m.verify_draft('只回答你好。',one,max_new_tokens=8,commit=False)
    assert identical.computed_input_tokens==2 and identical.verified_positions==1
    records.append({'one_candidate_computed':identical.computed_input_tokens,'cancel_recovery_equal':True})
    # Existing active cache and session switching remain exact-token safe.
    a=m.new_session();b=m.new_session()
    m.generate('记住代号蓝鲸7429。只回复记住了。',history=a,top_k=1,max_new_tokens=64)
    ca=m.draft('你今天',history=a)
    ra=m.verify_draft('你今天的直播',ca,history=a,max_new_tokens=32,commit=False)
    cb=m.draft('你今天',history=b)
    rb=m.verify_draft('你今天的直播',cb,history=b,max_new_tokens=32,commit=False)
    m._runtime.invalidate_active_cache()
    fb=m.verify_draft('你今天的直播',cb,history=b,max_new_tokens=32,commit=False)
    assert rb.output_ids==fb.output_ids
    records.append({'multi_round_reused':ra.reused_input_tokens,'other_session_reused':rb.reused_input_tokens,
        'session_no_foreign_history':not b._turns})
(root/'build/predgen100/prefix-correctness.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(records,ensure_ascii=False),flush=True)
