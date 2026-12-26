"""Reproduce reported truncated-input replies locally; no microphone/TTS/publication."""
import json
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from edge_llm import EdgeLLM


def consume(model, prepared, session, commit=False):
    chunks = []
    with model.resume_prepared(prepared, max_new_tokens=64, commit=commit) as stream:
        for chunk in stream:
            chunks.append({'text': chunk.text, 'ids': list(chunk.token_ids),
                           'finished': chunk.finished, 'reason': chunk.reason.name})
    result = stream.result
    return {'prepared_text': prepared.text, 'prepared_ids': list(prepared.candidate.ids),
            'answer': result.output_text, 'output_ids': list(result.output_ids),
            'chunks': chunks, 'cancelled': result.cancelled}


if __name__ == '__main__':
    out = APP.parent / 'logs/reproduce_truncated_reply.json'
    report = {'hardware': 'RTX4090 SM89, not Jetson', 'history': 'empty unless explicitly two-round',
              'persona': str(APP / 'persona.md'), 'cases': []}
    with EdgeLLM(APP / 'build/predgen/engine-sm89', history=False) as model:
        for text in ('你是', '你是谁呀'):
            plain = model.generate(text, history=False, top_k=1, temperature=1., top_p=1., max_new_tokens=64)
            prepared = model.prepare_candidate(text, history=False, max_draft_tokens=8)
            resumed = consume(model, prepared, None)
            # Invalidate KV metadata for a cold independent preparation reference.
            model._runtime.invalidate_active_cache()
            cold = consume(model, model.prepare_candidate(text, history=False), None)
            report['cases'].append({'input': text, 'ordinary_greedy': plain,
                                    'prepare_resume': resumed, 'cold_prepare_resume': cold,
                                    'ordinary_text_equal': plain == resumed['answer'],
                                    'warm_cold_ids_equal': resumed['output_ids'] == cold['output_ids']})
        session = model.new_session()
        first = consume(model, model.prepare_candidate('你是', history=session), session, commit=True)
        second_text = '你是谁呀有一点小哥哦他说你好想你了'
        second = consume(model, model.prepare_candidate(second_text, history=session), session, commit=True)
        report['two_round'] = {'first': first, 'second': second}
        report['loads'] = model.load_count
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for case in report['cases']:
        print(json.dumps({'input': case['input'], 'ordinary': case['ordinary_greedy'],
                          'resumed': case['prepare_resume']['answer'],
                          'cold': case['cold_prepare_resume']['answer'],
                          'text_equal': case['ordinary_text_equal'],
                          'ids_equal': case['warm_cold_ids_equal']}, ensure_ascii=False), flush=True)
    print('TWO_ROUND', json.dumps({k: v['answer'] for k, v in report['two_round'].items()}, ensure_ascii=False))
    print('RESULT', out)
