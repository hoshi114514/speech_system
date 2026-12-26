"""Offline semantic-turn choice probe: decide_turn on appended decision branch.

Real AWQ TensorRT model, RTX4090 only. Not a calibrated turn detector, no TTS,
no response generation, no speech_system changes.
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
    # Current user utterance examples grouped by intended state:
    # complete = enough to answer; incomplete = mid-thought/filler fragment;
    # backchannel = short acknowledgment/agreement not a new request.
    samples = [
        ('complete', '你今天的直播怎么样？'),
        ('complete', '我考上研究生了！终于成功了！'),
        ('complete', '今天升职了，快祝贺我吧！'),
        ('complete', '17乘以23等于多少？'),
        ('complete', 'Python怎么读取JSON文件？'),
        ('complete', '明天北京的天气怎么样？'),
        ('complete', '请把这段话翻译成英文。'),
        ('complete', '考试又没过，我觉得自己很没用。'),
        ('complete', '不是考试通过了，是又没过，别祝贺我。'),
        ('incomplete', '我想找一个'),
        ('incomplete', '今天天气'),
        ('incomplete', '帮我看看这个报错'),
        ('incomplete', '明天我想去北京然后'),
        ('incomplete', '怎么才能'),
        ('incomplete', '这个数据好像'),
        ('incomplete', '我们还是'),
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
            out = model.decide_turn(text, history=session)
            native = out.pop('native')
            rows.append({
                'expected': expected,
                'text': text,
                'decision': out['decision'],
                'label': out['label'],
                'relative_option_scores_not_calibrated': out['restricted_option_softmax_not_calibrated'],
                'raw_logits': out['raw_logits'],
                'label_mass': out['label_mass'],
                'full_output_vocab_ranks': out['full_output_vocab_ranks'],
                'reused_tokens': out['reused_tokens'],
                'computed_tokens': out['computed_tokens'],
                'wall_ms': out['wall_ms'],
                'native_ms': out['native_synchronized_ms'],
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
    result = {
        'hardware': 'RTX4090 SM89; NOT Jetson',
        'model': 'Qwen2.5-3B-Instruct AWQ W4A16 reduced-vocab 35749, TensorRT Edge-LLM owned runtime',
        'engine': str(APP / 'build/predgen/engine-sm89'),
        'context': scene,
        'persona': str(APP / 'persona.md'),
        'decision_labels': {'A': 'complete', 'B': 'incomplete', 'C': 'backchannel'},
        'note': 'Raw single-forward A/B/C readout on appended temporary decision branch. '
                'Prompt and option descriptions are heuristic and not calibrated. '
                'This small hand-written set is a feasibility probe, not accuracy benchmark.',
        'counts': counts,
        'per_expected': per_expected,
        'median_wall_ms': statistics.median(r['wall_ms'] for r in rows),
        'rows': rows,
    }
    (APP / 'build/turn_decision_results.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('COUNTS', json.dumps(counts, ensure_ascii=False))
    print('PER_EXPECTED', json.dumps(per_expected, ensure_ascii=False))
