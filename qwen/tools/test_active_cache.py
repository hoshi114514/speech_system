"""GPU regression for in-place prefix/history KV reuse; no second GPU cache."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_llm import EdgeLLM

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
args = parser.parse_args()
results = {}

def memory():
    cuda = ctypes.CDLL('libcudart.so.12')
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    assert cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
    rss = next(line for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))
    return {'gpu_used_bytes': total.value-free.value, 'rss': rss}

prompts = ['只回答你好。', '请计算17乘以23，只回答最终的阿拉伯数字。', '一加一等于几？',
           '一加一等于几？', '一加一等于几！']
with EdgeLLM(history=False, cache_persona=False) as m:
    reference = [m.generate(p, top_k=1, max_new_tokens=96) for p in prompts]
    results['uncached_metrics'] = dict(m.last_prefill_metrics)
    uncached_session = m.new_session()
    multi_prompts = ['记住：我的秘密代号是蓝鲸7429。只回复“记住了”。',
                     '我的秘密代号是什么？只回答代号。']
    multi_reference = [m.generate(p, top_k=1, max_new_tokens=128, history=uncached_session)
                       for p in multi_prompts]

with EdgeLLM() as m:
    results['prefix_tokens'] = m.persona_cache_tokens
    results['warmup_seconds'] = m.persona_warmup_seconds
    results['additional_snapshot_gpu_bytes'] = m.persona_cache_gpu_bytes
    results['loaded_memory'] = memory()
    cached = []
    results['cached_metrics'] = []
    for p in prompts:
        cached.append(m.generate(p, top_k=1, max_new_tokens=96, history=False))
        results['cached_metrics'].append(dict(m.last_prefill_metrics))
    assert cached == reference, (cached, reference)
    results['deterministic_equal'] = True
    assert all(x['reused_tokens'] >= m.persona_cache_tokens for x in results['cached_metrics'])
    a, b = m.new_session(), m.new_session()
    fact = '记住：我的秘密代号是蓝鲸7429。只回复“记住了”。'
    answer = m.generate(fact, top_k=1, max_new_tokens=128, history=a)
    assert len(a._turns) == 1, answer
    assert answer == multi_reference[0], (answer, multi_reference[0])
    followup = '我的秘密代号是什么？只回答代号。'
    answer = m.generate(followup, top_k=1, max_new_tokens=128, history=a)
    results['recall'] = answer
    results['history_reuse'] = dict(m.last_prefill_metrics)
    assert '7429' in answer, answer
    assert answer == multi_reference[1], (answer, multi_reference[1])
    streamed = m.new_session()
    for p, expected in zip(multi_prompts, multi_reference):
        output = ''.join(c.text for c in m.stream_generate(p, top_k=1,
                         max_new_tokens=128, history=streamed))
        assert output == expected, (output, expected)
    results['multiround_stream_uncached_equal'] = True
    assert m.last_prefill_metrics['reused_tokens'] > m.persona_cache_tokens
    other = m.generate(followup, top_k=1, max_new_tokens=128, history=b)
    assert '7429' not in other, other
    results['isolated_answer'] = other
    m.reset(a)
    reset = m.generate(followup, top_k=1, max_new_tokens=128, history=a)
    assert '7429' not in reset, reset
    results['reset_answer'] = reset
    before = list(a._turns)
    cancel = threading.Event()
    it = m.stream_generate('请列出一百种动物并详细介绍。', top_k=1,
                           max_new_tokens=256, history=a, cancel_event=cancel)
    next(it)
    cancel.set()
    list(it)
    assert a._turns == before
    it = m.stream_generate('请列出一百种动物并详细介绍。', top_k=1,
                           max_new_tokens=256, history=a)
    next(it)
    it.close()
    assert a._turns == before
    assert m.generate(prompts[1], top_k=1, max_new_tokens=96, history=False) == reference[1]
    m.generate('请详细介绍一百种动物。', top_k=1, max_new_tokens=1, history=a)
    assert a._turns == before
    assert m.generate(prompts[2], top_k=1, max_new_tokens=96, history=False) == reference[2]
    # Deliberately constrain budget so only old COMPLETE rounds can be removed.
    original_limit = m.max_input_tokens
    s = m.new_session()
    s._turns = [('旧事实。'*100, '旧答案。'*100), ('另一个旧事实。'*100, '旧答案。'*100)]
    m.max_input_tokens = m.persona_cache_tokens + 90
    request, _, retained = m._prepare('你好。', s, 64, top_k=1)
    assert retained == []
    assert m._runtime.count_input_tokens(request.requests[0].messages) <= m.max_input_tokens
    assert m.generate(prompts[0], top_k=1, max_new_tokens=96, history=s) == reference[0]
    assert all('旧' not in user for user, _ in s._turns)
    try:
        m.generate('过长内容。'*5000, top_k=1, max_new_tokens=64, history=s)
    except ValueError:
        pass
    else:
        raise AssertionError('oversized single message accepted')
    m.max_input_tokens = original_limit
    results['cancel_close_length_history_unchanged'] = True
    results['budget_trim_complete_rounds'] = True
    results['final_memory'] = memory()
    results['answers'] = cached
    # Raw n=1 prefill: empty-cache start-index sentinel must avoid decode graph.
    raw = m._binding.create_generation_request(
        [[m._binding.create_text_message('user', 'x')]], top_k=1,
        max_generate_length=8, apply_chat_template=False, add_generation_prompt=False)
    m._runtime.enable_active_cache(False)
    raw_reference = m._runtime.handle_request(raw).output_ids
    m._runtime.enable_active_cache(True)
    for _ in range(2):
        assert m._runtime.handle_request(raw).output_ids == raw_reference
        assert m._runtime.get_last_prefill_tokens() == (0, 1)
    results['single_token_safe'] = True
Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(results, ensure_ascii=False))
