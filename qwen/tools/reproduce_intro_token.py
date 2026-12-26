"""Reproduce self-introduction spelling and inspect full-vocab output token IDs."""
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))
from edge_llm import EdgeLLM

PROMPT = '嗯你能做个自我介绍吗'
N = 8


def summarize(ids, tokenizer):
    return {'ids': ids, 'pieces': [tokenizer.id_to_token(i) for i in ids],
            'decoded': tokenizer.decode(ids, skip_special_tokens=True)}


if __name__ == '__main__':
    engine = APP / 'build/predgen/engine-sm89'
    tokenizer = Tokenizer.from_file(str(engine / 'tokenizer.json'))
    report = {'prompt': PROMPT, 'engine': str(engine), 'sampling':
              {'temperature': .7, 'top_p': .9, 'top_k': 50},
              'note': 'No original KV cache is read. This probes whether the reduced-vocab runtime emits these literal token IDs.'}
    with EdgeLLM(engine, history=False) as model:
        normal = []
        for _ in range(N):
            chunks = list(model.stream_generate(PROMPT, history=False, temperature=.7,
                                                top_p=.9, top_k=50, max_new_tokens=96))
            ids = [token for c in chunks for token in c.token_ids]
            normal.append(summarize(ids, tokenizer))
        prepared = []
        for _ in range(N):
            state = model.prepare_candidate(PROMPT, history=False, max_draft_tokens=8)
            chunks = []
            with model.resume_prepared(state, max_new_tokens=96, commit=False) as stream:
                chunks = list(stream)
            ids = [token for c in chunks for token in c.token_ids]
            prepared.append(summarize(ids, tokenizer))
        report['normal_stream'] = normal
        report['prepare_resume'] = prepared
        report['loads'] = model.load_count
    output = ROOT / 'logs/reproduce_intro_tokens.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'normal_stream': normal, 'prepare_resume': prepared,
                      'loads': report['loads'], 'result': str(output)}, ensure_ascii=False, indent=2))
