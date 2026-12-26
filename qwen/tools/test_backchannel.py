"""Binary backchannel probe: decide_backchannel on appended decision branch.

Turn completeness is external (Turn model); this probe only asks whether a
complete turn is a simple backchannel. Real AWQ TensorRT on RTX4090 only.
"""
import json
import statistics
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from edge_llm import EdgeLLM

if __name__ == '__main__':
    old = json.loads((APP / 'build/tone_branch_results.json').read_text())
    scene = old['scene']
    samples = [
        ('not_backchannel', '你今天的直播怎么样？'),
        ('not_backchannel', '我考上研究生了！终于成功了！'),
        ('not_backchannel', '今天升职了，快祝贺我吧！'),
        ('not_backchannel', '17乘以23等于多少？'),
        ('not_backchannel', 'Python怎么读取JSON文件？'),
        ('not_backchannel', '明天北京的天气怎么样？'),
        ('not_backchannel', '请把这段话翻译成英文。'),
        ('not_backchannel', '考试又没过，我觉得自己很没用。'),
        ('not_backchannel', '不是考试通过了，是又没过，别祝贺我。'),
        ('not_backchannel', '我想找一个'),
        ('not_backchannel', '今天天气'),
        ('not_backchannel', '帮我看看这个报错'),
        ('not_backchannel', '明天我想去北京然后'),
        ('not_backchannel', '怎么才能'),
        ('not_backchannel', '这个数据好像'),
        ('not_backchannel', '我们还是'),
        ('backchannel', '嗯'),
        ('backchannel', '可以'),
        ('backchannel', '好的'),
        ('backchannel', '哦'),
        ('backchannel', '对'),
        ('backchannel', '好的谢谢'),
        ('backchannel', '行吧'),
        ('backchannel', '嗯嗯'),
        ('backchannel', '哈哈'),
        ('backchannel', '是的是的'),
    ]
    rows = []
    with EdgeLLM(APP / 'build/predgen/engine-sm89', history=False) as model:
        session = model.new_session()
        session._turns = [(scene['previous_user'], scene['previous_answer'])]
        for expected, text in samples:
            out = model.decide_backchannel(text, history=session)
            native = out.pop('native')
            rows.append({
                'expected': expected, 'text': text,
                'decision': out['decision'], 'is_backchannel': out['is_backchannel'],
                'label': out['label'],
                'relative_option_scores_not_calibrated': out['restricted_option_softmax_not_calibrated'],
                'raw_logits': out['raw_logits'], 'label_mass': out['label_mass'],
                'full_output_vocab_ranks': out['full_output_vocab_ranks'],
                'reused_tokens': out['reused_tokens'], 'computed_tokens': out['computed_tokens'],
                'wall_ms': out['wall_ms'], 'native_ms': out['native_synchronized_ms'],
                'prompt': native.formatted_prompt,
            })
            print(json.dumps({k: rows[-1][k] for k in (
                'expected', 'text', 'decision', 'label', 'reused_tokens',
                'computed_tokens', 'wall_ms')}, ensure_ascii=False), flush=True)
    counts = {}
    per_expected = {}
    for r in rows:
        counts[r['decision']] = counts.get(r['decision'], 0) + 1
        per_expected.setdefault(r['expected'], {})
        per_expected[r['expected']][r['decision']] = per_expected[r['expected']].get(r['decision'], 0) + 1
    correct = sum(r['expected'] == r['decision'] for r in rows)
    result = {
        'hardware': 'RTX4090 SM89; NOT Jetson',
        'model': 'Qwen2.5-3B-Instruct AWQ W4A16 reduced-vocab 35749, TensorRT Edge-LLM owned runtime',
        'engine': str(APP / 'build/predgen/engine-sm89'),
        'context': scene, 'persona': str(APP / 'persona.md'),
        'decision_labels': {'A': 'backchannel', 'B': 'not_backchannel'},
        'note': 'Binary raw single-forward A/B readout on appended temporary decision branch. '
                'Turn completeness is external; this only detects simple backchannel. '
                'Small hand-written feasibility probe, not calibrated accuracy.',
        'correct': correct, 'total': len(rows), 'counts': counts,
        'per_expected': per_expected,
        'median_wall_ms': statistics.median(r['wall_ms'] for r in rows),
        'rows': rows,
    }
    (APP / 'build/backchannel_results.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('CORRECT', correct, '/', len(rows), 'COUNTS', json.dumps(counts, ensure_ascii=False))
    print('PER_EXPECTED', json.dumps(per_expected, ensure_ascii=False))
