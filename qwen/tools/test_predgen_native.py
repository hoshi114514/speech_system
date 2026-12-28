"""Real GPU regression: batched causal logits vs forced-prefix position reference."""
import sys
from pathlib import Path
import json
import threading
import time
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
with EdgeLLM(engine, history=False) as m:
    def req(text,length=32):
        return m._prepare(text,False,length,temperature=1.,top_p=1.,top_k=1)[0]
    draft=m.draft('你今天')
    ids=list(draft.ids)
    text='你今天的直播'
    result=m._runtime.verify_draft(req(text),ids,3)
    matrix=np.asarray(result.logits).reshape(-1,result.vocab_size)
    sequential=m._runtime.verify_draft(req(text),ids,3,[],True)
    sequential_matrix=np.asarray(sequential.logits).reshape(-1,result.vocab_size)
    sequential_deltas=np.max(np.abs(sequential_matrix-matrix),axis=1)
    assert np.array_equal(np.argmax(sequential_matrix,axis=1),np.argmax(matrix,axis=1))
    assert float(np.max(sequential_deltas)) < .25
    from safetensors.numpy import load_file
    vocab_map=next(iter(load_file(str(engine/'vocab_map.safetensors')).values())).reshape(-1)
    sequential_ranks=[]
    for i,token in enumerate(ids):
        j=int(np.flatnonzero(vocab_map==token)[0])
        row=sequential_matrix[i]
        rank=1+int(np.count_nonzero(row>row[j]))+int(np.count_nonzero(row[:j]==row[j]))
        sequential_ranks.append(rank)
        assert rank==result.ranks[i], (i,rank,result.ranks[i])
    records.append({'actual_sequential_decode_max_abs_diffs':sequential_deltas.tolist(),
        'actual_sequential_ranks':sequential_ranks})
    comparisons=[]
    for i in range(len(ids)):
        # Each reference prefill teacher-forces exactly the prior candidate IDs,
        # so row0 is the sequential target distribution at candidate position i.
        ref=m._runtime.verify_draft(req(text),[ids[i]],3,ids[:i])
        row=np.asarray(ref.logits[:ref.vocab_size])
        delta=float(np.max(np.abs(row-matrix[i])))
        assert ref.top_ids[0]==result.top_ids[i], (i,ref.top_ids,result.top_ids)
        assert ref.ranks[0]==result.ranks[i], (i,ref.ranks,result.ranks)
        assert delta < .25, (i,delta)
        comparisons.append({'position':i,'max_abs_logit_diff':delta,'rank':ref.ranks[0]})
    accepted=list(result.accepted_ids)
    # Fresh prefix-only prefill predicts the same rejection replacement and
    # continues from separately recomputed KV, rather than rejected draft KV.
    if len(accepted)<len(ids):
        ref=m._runtime.verify_draft(req(text,32-len(accepted)),[ids[len(accepted)]],3,accepted)
        assert ref.ranks[0]>3
        assert list(result.output_ids)==accepted+list(ref.output_ids)
    records.append({'teacher_forcing':comparisons,'accepted':accepted,'continuation_equal':True})
    for k in (3,5):
        candidate=m.draft('你今天')
        for latest in ('你今天的直播','你今天的直播怎么样'):
            before=time.perf_counter()
            out=m.verify_draft(latest,candidate,accept_top_k=k,max_new_tokens=32,commit=False)
            records.append({'latest':latest,'k':k,'ranks':out.ranks,'accepted_ids':out.accepted_ids,
                'accepted_text':out.accepted_text,'output_ids':out.output_ids,'output':out.output_text,
                'seconds_verify_plus_continue':time.perf_counter()-before,
                'verification_seconds':out.verification_seconds,'continuation_seconds':out.continuation_seconds,
                'written_kv':out.written_kv})
            # Next stage uses raw original IDs from a new bounded draft, not strings.
            candidate=m.draft(latest)
    s=m.new_session()
    candidate=m.draft('你今天',history=s)
    assert not s._turns
    m.reset(s)
    try: m.verify_draft('你今天的直播',candidate,history=s)
    except ValueError: pass
    else: raise AssertionError('stale session draft accepted')
    candidate=m.draft('你今天',history=s)
    try: m.verify_draft('你今天的直播',candidate,history=m.new_session())
    except ValueError: pass
    else: raise AssertionError('cross-session draft accepted')
    cancelled=threading.Event(); cancelled.set()
    try: m.verify_draft('你今天的直播',candidate,history=s,cancel_event=cancelled)
    except RuntimeError: pass
    else: raise AssertionError('cancel ignored')
    assert not s._turns
    output=m.verify_draft('你今天的直播',candidate,history=s,max_new_tokens=64)
    assert len(s._turns)==1 and s._turns[0][0]=='你今天的直播'
    # Active-cache metadata after verification must contain only truly written KV.
    follow='请计算17乘以23，只回答最终的阿拉伯数字。'
    cached_follow=m.generate(follow,history=s,top_k=1,max_new_tokens=32)
    copied=m.new_session(); copied._turns=list(s._turns[:-1])
    m._runtime.invalidate_active_cache()
    fresh_follow=m.generate(follow,history=copied,top_k=1,max_new_tokens=32)
    assert cached_follow==fresh_follow
    for bad_ids in ([],[-1],[m._runtime.verify_draft(req('你好'),list(candidate.ids),3).eos_id,1],list(candidate.ids)*2):
        try: m._runtime.verify_draft(req('你好'),bad_ids,3)
        except RuntimeError: pass
        else: raise AssertionError('invalid IDs accepted')
    try: m.verify_draft('长'*5000,m.draft('你好'),history=False)
    except ValueError: pass
    else: raise AssertionError('budget ignored')
    # All-accepted and EOS cases under the unchanged prompt must reproduce AR.
    short=m.draft('只回答你好。')
    same=m.verify_draft('只回答你好。',short,max_new_tokens=32,commit=False)
    assert list(same.accepted_ids)==list(short.ids)
    assert list(same.output_ids)==list(m._runtime.handle_request(req('只回答你好。',32)).output_ids[0])
    assert same.output_ids[-1]==same.eos_id
    # Cancellation during native prefill/AR is observed without adopting history.
    mid_session=m.new_session()
    long_draft=m.draft('请列出一百种动物并逐一介绍。',history=mid_session)
    mid=threading.Event()
    timer=threading.Timer(.025,mid.set); timer.start()
    try:
        interrupted=m.verify_draft('请列出一百种动物并逐一介绍。',long_draft,
            history=mid_session,max_new_tokens=256,cancel_event=mid)
    finally: timer.join()
    assert interrupted.cancelled and not mid_session._turns
    assert '391' in m.generate('请计算17乘以23，只回答最终的阿拉伯数字。',top_k=1,max_new_tokens=32)
(root/'build/predgen100/native-correctness.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(records,ensure_ascii=False),flush=True)
