"""Offline append-decision rollback regression and synchronized 4090 wall benchmarks."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import threading
import time
import numpy as np
from tokenizers import Tokenizer
from safetensors.numpy import load_file
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from edge_llm import EdgeLLM
from test_tone_choices import SYSTEM, SAMPLES, percentile


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine', type=Path, default=ROOT/'build/predgen/engine-sm89')
    ap.add_argument('--output', type=Path, default=ROOT/'build/tone_branch_results.json')
    ap.add_argument('--repeats', type=int, default=7)
    args = ap.parse_args()
    cuda = ctypes.CDLL('/usr/local/cuda-12.2/lib64/libcudart.so')
    def sync():
        assert cuda.cudaDeviceSynchronize() == 0
    def memory():
        sync(); free, total = ctypes.c_size_t(), ctypes.c_size_t()
        assert cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
        return total.value-free.value
    def timed(fn):
        sync(); t = time.perf_counter(); value = fn(); sync()
        return value, (time.perf_counter()-t)*1000
    tok = Tokenizer.from_file(str(args.engine/'tokenizer.json'))
    mapping = next(iter(load_file(str(args.engine/'vocab_map.safetensors')).values())).reshape(-1).tolist()
    result = {'hardware': 'RTX4090 SM89; NOT Jetson', 'engine': str(args.engine),
              'timing': 'synchronized host wall time, includes native/CPU work; NOT kernel time; excludes model load',
              'rows': [], 'semantic_samples': []}
    with EdgeLLM(args.engine, history=False) as m:
        result['persona_tokens'] = m.persona_cache_tokens
        result['additional_snapshot_gpu_bytes'] = m.persona_cache_gpu_bytes
        s = m.new_session()
        previous = '今天直播结束了，有点累。'
        previous_answer = m.generate(previous, history=s, top_k=1, max_new_tokens=128)
        assert len(s._turns) == 1
        text = '你今天的直播怎么样？'
        result['scene'] = {'previous_user': previous, 'previous_answer': previous_answer, 'question': text}
        before = list(s._turns)
        def prepare(): return m.prepare_candidate(text, history=s)
        stable = prepare()
        result['gpu_used_before_branch_bytes'] = memory()
        d = m.decide_tone(text, history=s, diagnostic_full_logits=True)
        n = d.pop('native')
        result['first_branch'] = dict(d)
        result['first_branch']['formatted_prompt'] = n.formatted_prompt
        assert n.prompt_ids == tok.encode(n.formatted_prompt, add_special_tokens=False).ids
        assert n.choice_ids == [tok.encode(c, add_special_tokens=False).ids[0] for c in 'ABC']
        assert all(mapping[i] == original for i, original in zip(n.output_indices, n.choice_ids))
        assert n.scores == [n.full_logits[i] for i in n.output_indices]
        assert not m.prepared_matches(stable, text, history=s)
        try: list(m.resume_prepared(stable, commit=False))
        except ValueError: pass
        else: raise AssertionError('branch left old lease valid')
        # Cold oracle uses the IDENTICAL native-templated branch, no active reuse.
        base, branch = m._tone_requests(text, s)
        oracle = m._runtime.score_choices(branch, list('ABC'), True)
        delta = np.abs(np.asarray(n.full_logits)-oracle.full_logits)
        def ranks(r):
            a = np.asarray(r.full_logits)
            return [1+int(np.sum(a>a[i]))+int(np.sum(a[:i]==a[i])) for i in r.output_indices]
        # Different FP16 prefill partitioning is not bit-exact. Record actual
        # differences and ranks instead of falsely asserting exact logit equality.
        assert np.allclose(n.scores, oracle.scores, atol=.5, rtol=0), (n.scores, oracle.scores)
        assert ranks(n) == ranks(oracle), (ranks(n), ranks(oracle))
        result['oracle'] = {'cached_scores': n.scores, 'cold_scores': oracle.scores,
            'max_abs_full_logits': float(delta.max()), 'label_ranks': ranks(n),
            'label_ranks_match': True, 'label_argmax_match': int(np.argmax(n.scores)) == int(np.argmax(oracle.scores))}
        # Formal answer cold vs branch+prepare+resume, never commits either.
        m._runtime.invalidate_active_cache()
        ref = m.prepare_candidate(text, history=s)
        with m.resume_prepared(ref, max_new_tokens=64, commit=False) as stream: list(stream)
        reference = list(stream.result.output_ids)
        m.decide_tone(text, history=s)
        p = prepare()
        with m.resume_prepared(p, max_new_tokens=64, commit=False) as stream: list(stream)
        assert list(stream.result.output_ids) == reference
        assert stream.result.computed_input_tokens == 0
        ordinary = m.generate(text, history=s, top_k=1, top_p=1., temperature=1., max_new_tokens=64)
        # Ordinary public generate commits on EOS, so remove only that TEST turn.
        if s._turns != before:
            assert s._turns[:-1] == before
            s._turns = list(before); s._version += 1
        assert ordinary == stream.result.output_text
        result['formal_reply'] = {'cached_uncached_ids_equal': True, 'ordinary_greedy_equal': True, 'resume_computed_tokens': 0,
            'answer': stream.result.output_text, 'prepare_reused': p.state.reused_input_tokens,
            'prepare_computed': p.state.computed_input_tokens}
        assert s._turns == before
        # Balanced repetitions: each arm starts from identical stable scene prepared KV.
        for repeat in range(args.repeats):
            for arm in ('no_decision', 'short_baseline', 'append_decision'):
                prepare()
                t = time.perf_counter(); decision_ms = 0.; decision = {}
                if arm == 'append_decision':
                    decision, decision_ms = timed(lambda: m.decide_tone(text, history=s))
                    decision.pop('native')
                elif arm == 'short_baseline':
                    req = m._binding.create_generation_request([[
                        m._binding.create_text_message('system', SYSTEM),
                        m._binding.create_text_message('user', '当前文本：'+text)]], max_generate_length=1)
                    raw, decision_ms = timed(lambda: m._runtime.score_choices(req, list('ABC'), False))
                    decision = {'reused_tokens': raw.reused_input_tokens, 'computed_tokens': raw.computed_input_tokens}
                p, prepare_ms = timed(prepare)
                total_ms = (time.perf_counter()-t)*1000
                with m.resume_prepared(p, max_new_tokens=64, commit=False) as stream: list(stream)
                assert list(stream.result.output_ids) == reference
                row = {'repeat': repeat, 'arm': arm, 'decision_ms': decision_ms, 'prepare_ms': prepare_ms,
                    'total_decide_prepare_ms': total_ms, 'decision': decision,
                    'prepare_reused': p.state.reused_input_tokens, 'prepare_computed': p.state.computed_input_tokens,
                    'answer': stream.result.output_text, 'resume_computed': stream.result.computed_input_tokens}
                result['rows'].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        result['latency'] = {arm: {stage: percentile([r[stage] for r in result['rows'] if r['arm']==arm])
            for stage in ('decision_ms', 'prepare_ms', 'total_decide_prepare_ms')}
            for arm in ('no_decision', 'short_baseline', 'append_decision')}
        # Changed and retracted ASR, reuse last scene rather than rewarming persona.
        result['changes'] = []
        for changed in ('你今天的直播怎么样？我考试通过了！', '你今天', '不是考试通过了，是又没过，别祝贺我。'):
            d = m.decide_tone(changed, history=s); d.pop('native')
            p = m.prepare_candidate(changed, history=s)
            assert d['reused_tokens'] >= m.persona_cache_tokens and p.state.reused_input_tokens >= m.persona_cache_tokens
            assert s._turns == before
            result['changes'].append({'text': changed, 'decision': d,
                'prepare_reused': p.state.reused_input_tokens, 'prepare_computed': p.state.computed_input_tokens})
        for name, sample in SAMPLES:
            d = m.decide_tone(sample, history=s, diagnostic_full_logits=True); n = d.pop('native')
            a = np.asarray(n.full_logits, dtype=np.float64)
            prob = np.exp(a-a.max()); prob /= prob.sum()
            top = int(np.argmax(a))
            d.update(name=name, text=sample, label_mass=float(sum(prob[i] for i in n.output_indices)),
                label_ranks=ranks(n), top1_original_id=mapping[top], top1_text=tok.decode([mapping[top]]))
            result['semantic_samples'].append(d)
        result['gpu_used_after_branch_bytes'] = memory()
        result['additional_gpu_used_bytes'] = result['gpu_used_after_branch_bytes']-result['gpu_used_before_branch_bytes']
        # Cancellation supported at synchronous call boundaries, no fake kernel interruption.
        p = prepare(); event = threading.Event(); event.set()
        try: m.decide_tone(text, history=s, cancel_event=event)
        except RuntimeError: pass
        else: raise AssertionError('pre-cancel ignored')
        assert m.prepared_matches(p, text, history=s)
        event.clear(); m._runtime.invalidate_active_cache()
        timer = threading.Timer(.001, event.set); timer.start()
        try:
            try: m.decide_tone(text, history=s, cancel_event=event)
            except RuntimeError: pass
            else: raise AssertionError('inflight cancellation ignored')
        finally: timer.join()
        p = prepare(); assert p.state.reused_input_tokens == 0
        # Native validation failure revokes metadata, no branch prefix published.
        base, branch = m._tone_requests(text, s)
        try: m._runtime.score_choices_branch(branch, base, ['not a single token choice'], False)
        except RuntimeError: pass
        else: raise AssertionError('invalid label accepted')
        p = prepare(); assert p.state.reused_input_tokens == 0
        assert s._turns == before
        result['contracts'] = {'history_unchanged': True, 'old_lease_rejected': True,
            'cancel_before_keeps_lease': True, 'cancel_during_clears_metadata': True,
            'native_failure_clears_metadata': True, 'single_forward_no_sampling': True}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'latency': result['latency'], 'memory': result['additional_gpu_used_bytes']}, ensure_ascii=False))

if __name__ == '__main__': main()
