"""Repeat the previous tone samples with the user's simplified prompt."""
import json
from pathlib import Path
import sys
from collections import Counter

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from edge_llm import EdgeLLM

if __name__ == '__main__':
    old = json.loads((APP / 'build/tone_branch_results.json').read_text())
    rows = []
    with EdgeLLM(APP / 'build/predgen/engine-sm89', history=False) as model:
        session = model.new_session()
        scene = old['scene']
        # Use exactly the same committed prior dialogue, not a newly sampled reply.
        session._turns = [(scene['previous_user'], scene['previous_answer'])]
        for previous in old['semantic_samples']:
            result = model.decide_tone(previous['text'], history=session)
            native = result.pop('native')
            row = {'text': previous['text'], 'old_tone': previous['tone'],
                   'new_tone': result['tone'], 'label': result['label'],
                   'relative_option_scores_not_calibrated': result['restricted_option_softmax_not_calibrated'],
                   'label_mass': result['label_mass'], 'wall_ms': result['wall_ms'],
                   'reused_tokens': result['reused_tokens'], 'computed_tokens': result['computed_tokens']}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        output = {'hardware': 'RTX4090; NOT Jetson',
                  'prompt': 'Question: 只根据当前文本选择助手回复语气。应使用哪种语气？\nOptions:\nA. happy，开心明快，适合明确喜讯、祝贺、成功\nB. calm，平静自然，适合普通问答、技术、计算、中性或含糊内容\nC. gentle，温柔低缓安抚，适合难过、失败、失落、丧失或需要安慰\nAnswer with the letter only.',
                  'state_text_retained': True,
                  'context': scene, 'persona': str(APP / 'persona.md'),
                  'rows': rows, 'counts': dict(Counter(r['new_tone'] for r in rows)),
                  'notes': 'Input text is also provided in State. No TTS or formal answer generated. Compared with original tone_branch_results, only Question wording is simplified; original option descriptions, State and letter-only requirement preserved.'}
        (APP / 'build/tone_question_only_results.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
