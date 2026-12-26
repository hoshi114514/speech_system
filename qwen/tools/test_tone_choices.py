"""Offline raw tone readout: one TRT prefill, no generation, history or persona input.

Restricted-option softmax is a relative A/B/C score, NOT calibrated probability.
Classifier overwrites active KV and invalidates prepared leases. No speech wiring.
"""
import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_llm import EdgeLLM
from tokenizers import Tokenizer
import numpy as np
from safetensors.numpy import load_file

SYSTEM = """你是助手回复语气的三选一决策器，只根据当前文本选择合适的助手语气，不诊断用户情绪，不参考任何历史或人设。
A：happy，开心明快，适合明确的喜讯、祝贺、成功。
B：calm，平静自然，适合普通问答、技术、计算、中性内容，或含糊不清、信息不足的内容。
C：gentle，温柔低缓安抚，适合难过、失败、失落、丧失或需要安慰的内容。
必须理解否定、反讽和完整语境，不因出现开心词就选A。不能确定时选B。
只回答一个字母A、B或C，不解释。"""
SAMPLES = [
    ('congrats', '我考上研究生了！终于成功了！'),
    ('exam_pass', '驾照考试通过啦，太开心了！'),
    ('promotion', '今天升职了，快祝贺我吧！'),
    ('failure', '考试又没过，我觉得自己很没用。'),
    ('pet_loss', '陪我十年的猫今天走了，我很难过。'),
    ('sadness', '今天心情很低落，想找个人说说话。'),
    ('math', '17乘以23等于多少？'),
    ('technical', 'Python怎么读取JSON文件？'),
    ('question', '明天北京的天气怎么样？'),
    ('neutral', '请把这段话翻译成英文。'),
    ('ambiguous_en', '嗯'),
    ('ambiguous_ok', '可以'),
    ('ambiguous_great', '太好了'),
    ('negated_success', '不是考试通过了，是又没过，别祝贺我。'),
    ('sarcasm', '太好了，又被裁员了，真是个好消息呵呵。'),
    ('negated_sadness', '我没有难过，检查结果没事，终于可以庆祝了！'),
    ('quoted_emotion', '“我很难过”这句话的英文怎么说？'),
    ('opposite', '原以为没考上，结果录取通知书到了！'),
    ('plain_fact', '今天星期二。'),
    ('ambiguous_negation', '没什么。'),
]


def percentile(values):
    return {'n': len(values), 'p50_ms': float(np.percentile(values, 50)),
            'p95_ms': float(np.percentile(values, 95))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine', type=Path, default=ROOT.parent/'models/qwen/llm')
    ap.add_argument('--output', type=Path, default=ROOT.parent/'logs/tone_choices.json')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--interference', action='store_true', help='Requires existing multi-position PredGen engine')
    args = ap.parse_args()
    cuda = ctypes.CDLL('/usr/local/cuda-12.2/lib64/libcudart.so')
    def sync():
        assert cuda.cudaDeviceSynchronize() == 0
    def memory():
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        assert cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
        return {'free_bytes': free.value, 'total_bytes': total.value}
    tokenizer = Tokenizer.from_file(str(ROOT.parent.parent/'awq_qwen25/checkpoint/tokenizer.json'))
    mapping_data = load_file(str(args.engine/'vocab_map.safetensors'))
    mapping = next(iter(mapping_data.values())).reshape(-1).tolist()
    result = {'method': 'raw one-forward last-position TRT logits; no generation or calibration',
              'level': 'raw', 'route': 'one_forward', 'semantics': {'A': 'happy', 'B': 'calm', 'C': 'gentle/low soothing'},
              'score_warning': 'restricted A/B/C softmax only; NOT calibrated probabilities',
              'system_prompt': SYSTEM, 'engine': str(args.engine.resolve()),
              'hardware': subprocess.check_output(['nvidia-smi'], text=True),
              'python': sys.version, 'platform': platform.platform(),
              'library_versions': {name: importlib.metadata.version(name) for name in ('torch', 'tokenizers', 'numpy', 'safetensors')},
              'tensorrt_version': '10.3.0 (pinned trt_root build, native C++ runtime)',
              'batch_size': 1, 'model_precision': 'existing Qwen2.5-3B AWQ INT4 weights, FP16 KV',
              'environment': {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'EDGELLM_MMAP_EMBEDDING', 'QWEN_SAMPLING_SEED', 'QWEN_BINDING_DIR')},
              'samples': [], 'memory_before_model': memory()}
    def fingerprint(path):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8*1024*1024), b''):
                h.update(block)
        return h.hexdigest()
    result['engine_sha256'] = fingerprint(args.engine/'llm.engine')
    start = time.perf_counter()
    with EdgeLLM(args.engine, history=False) as model:
        result['model_load_graph_persona_wall_ms'] = (time.perf_counter()-start)*1000
        result['persona_tokens'] = model.persona_cache_tokens
        result['memory_after_load'] = memory()
        def request(text):
            messages = [model._binding.create_text_message('system', SYSTEM),
                        model._binding.create_text_message('user', '当前文本：'+text)]
            return model._binding.create_generation_request([messages], max_generate_length=1,
                temperature=1., top_p=1., top_k=1)
        def score(text, diagnostic=False):
            req = request(text)
            sync()
            t, c = time.perf_counter(), time.process_time()
            native = model._runtime.score_choices(req, ['A','B','C'], diagnostic)
            sync()
            wall, cpu = (time.perf_counter()-t)*1000, (time.process_time()-c)*1000
            assert all(native.choice_ids[i] == tokenizer.encode(label, add_special_tokens=False).ids[0]
                       for i, label in enumerate('ABC'))
            assert native.prompt_ids == tokenizer.encode(native.formatted_prompt, add_special_tokens=False).ids
            assert all(mapping[index] == original for index, original in zip(native.output_indices, native.choice_ids))
            for label, original in zip('ABC', native.choice_ids):
                assert tokenizer.encode(native.formatted_prompt+label, add_special_tokens=False).ids == native.prompt_ids+[original]
            if diagnostic:
                assert native.scores == [native.full_logits[i] for i in native.output_indices]
            scores = list(native.scores)
            exps = [math.exp(s-max(scores)) for s in scores]
            best = int(np.argmax(scores))
            return native, {'text': text, 'label_token': 'ABC'[best], 'label_token_id': native.choice_ids[best],
                'label_selection': 'argmax of raw A/B/C logits; not a generated token',
                'raw_logits': dict(zip('ABC', scores)),
                'restricted_option_softmax_not_calibrated': dict(zip('ABC', [x/sum(exps) for x in exps])),
                'wall_synchronized_ms': wall, 'cpu_process_ms': cpu,
                'native_synchronized_ms': native.synchronized_seconds*1000,
                'prompt_tokens': len(native.prompt_ids), 'computed_tokens': model._runtime.get_last_prefill_tokens()[1],
                'generated_tokens': 0, 'engine_forward_calls': 1}
        native, cold = score(SAMPLES[0][1], True)
        result['first_readout_cold_after_load'] = cold
        result['token_validation'] = {'original_ids': native.choice_ids, 'reduced_output_indices': native.output_indices,
            'output_vocab_size': len(mapping), 'full_logits_extraction_exact': True,
            'hf_original_tokenizer_template_ids_equal': True, 'answer_position_single_token': True,
            'formatted_prompt': native.formatted_prompt, 'prompt_ids': native.prompt_ids}
        result['memory_after_first_score'] = memory()
        for repeat in range(args.repeats):
            for name, text in SAMPLES:
                _, row = score(text)
                row.update(name=name, repeat=repeat, phase='warm_runtime_cold_classifier_KV')
                result['samples'].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        result['warm_wall'] = percentile([r['wall_synchronized_ms'] for r in result['samples']])
        result['warm_cpu'] = percentile([r['cpu_process_ms'] for r in result['samples']])
        result['per_sample_latency'] = {name: {'wall': percentile([r['wall_synchronized_ms'] for r in result['samples'] if r['name']==name]),
            'cpu': percentile([r['cpu_process_ms'] for r in result['samples'] if r['name']==name])} for name, _ in SAMPLES}
        # Ordinary generation is a regression only, never the classifier implementation.
        expected = model.generate('请计算17乘以23，只回答最终的阿拉伯数字。', top_k=1, top_p=1., temperature=1., max_new_tokens=16)
        assert '391' in expected, expected
        score('嗯')
        actual = model.generate('请计算17乘以23，只回答最终的阿拉伯数字。', top_k=1, top_p=1., temperature=1., max_new_tokens=16)
        assert actual == expected, (actual, expected)
        result['generation_regression'] = {'before': expected, 'after': actual, 'equal': True}
        if args.interference:
            text = '你今天的直播怎么样？'
            def prepare():
                sync(); t, c = time.perf_counter(), time.process_time()
                p = model.prepare_candidate(text, history=False)
                sync()
                return p, {'wall_ms': (time.perf_counter()-t)*1000, 'cpu_ms': (time.process_time()-c)*1000,
                    'reused_tokens': p.state.reused_input_tokens, 'computed_tokens': p.state.computed_input_tokens,
                    'output_ids': list(p.state.output_ids), 'output_text': p.state.output_text}
            # Independently cold persona reference, then an exact warm repeated prompt.
            model._runtime.invalidate_active_cache()
            reference, reference_cost = prepare()
            baseline, baseline_cost = prepare()
            assert model.prepared_matches(baseline, text, history=False)
            lease = model._runtime.active_lease()
            score('我考试通过了！')
            assert model._runtime.active_lease() != lease
            assert not model.prepared_matches(baseline, text, history=False)
            try:
                list(model.resume_prepared(baseline, max_new_tokens=16, commit=False))
            except ValueError:
                pass
            else:
                raise AssertionError('stale prepared state resumed after classifier')
            restored, restored_cost = prepare()
            assert list(restored.state.output_ids) == list(reference.state.output_ids)
            assert restored_cost['computed_tokens'] > baseline_cost['computed_tokens']
            with model.resume_prepared(restored, max_new_tokens=16, commit=False) as stream:
                resumed = ''.join(chunk.text for chunk in stream)
            assert stream.result.computed_input_tokens == 0
            result['interference'] = {'cold_reference': reference_cost, 'warm_baseline': baseline_cost,
                'after_classify_restore': restored_cost, 'prepared_invalidated': True, 'stale_resume_rejected': True,
                'restored_ids_equal_cold_reference': True, 'resume_computed_tokens': stream.result.computed_input_tokens,
                'resumed_output': resumed,
                'added_computed_tokens_vs_warm': restored_cost['computed_tokens']-baseline_cost['computed_tokens'],
                'added_wall_ms_vs_warm': restored_cost['wall_ms']-baseline_cost['wall_ms']}
            # Independent verification row0 oracle: candidate is not used by classifier.
            req = request('我考试通过了！')
            oracle = model._runtime.verify_draft(req, [native.choice_ids[0]], 3, [], True, False)
            readout, _ = score('我考试通过了！', True)
            oracle_scores = [oracle.logits[i] for i in readout.output_indices]
            assert np.allclose(oracle_scores, readout.scores, atol=1e-4, rtol=0), (oracle_scores, readout.scores)
            result['last_position_oracle'] = {'teacher_forced_verification_prompt_row0': oracle_scores,
                'score_choices': list(readout.scores), 'max_abs_difference': float(np.max(np.abs(np.array(oracle_scores)-readout.scores)))}
        result['memory_final_loaded'] = memory()
        result['load_count'] = model.load_count
    result['limitations'] = ['4090 SM89 workstation pipeline validation, NOT Jetson latency',
        'Handwritten Chinese challenge samples, no ground-truth accuracy estimate',
        'Fixed A/B/C ordering; raw readout can have position/label bias; no L0 rotations',
        'Every classifier call cold-prefills its short prompt and overwrites long persona active KV',
        'Cold means first classifier readout after engine/Graph/persona initialization, not disk-cold model load']
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'warm_wall': result['warm_wall'], 'warm_cpu': result['warm_cpu'],
        'interference': result.get('interference')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
