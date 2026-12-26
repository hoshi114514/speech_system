"""Measure label format mass: exact AnyJev prompt vs separate assistant-prefill arm.

No L0, no calibration and no token generation. Full vocabulary below means the
ACTUAL reduced model output vocabulary (35749), not the original 151936 logits.
"""
import sys
import json
from pathlib import Path
import time
import numpy as np
from safetensors.numpy import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tone_choices import ROOT, SYSTEM, SAMPLES
sys.path.insert(0, str(ROOT))
from edge_llm import EdgeLLM
from tokenizers import Tokenizer

DEFAULT_SYSTEM = ('You are a decision function. You will be given a state and one question. '
                  'Reply with the answer label only: no words, no punctuation, no explanation.')
QUESTION = ('只根据当前文本选择助手回复语气，不诊断用户情绪。理解否定、反讽和引用；'
            '中性、含糊或信息不足时选平静。应使用哪种语气？')
OPTIONS = ['happy，开心明快，适合明确喜讯、祝贺、成功',
           'calm，平静自然，适合普通问答、技术、计算、中性或含糊内容',
           'gentle，温柔低缓安抚，适合难过、失败、失落、丧失或需要安慰']

def main():
    engine = ROOT.parent/'models/qwen/llm'
    tok = Tokenizer.from_file(str(engine/'tokenizer.json'))
    mapping = next(iter(load_file(str(engine/'vocab_map.safetensors')).values())).reshape(-1).tolist()
    rows = []
    with EdgeLLM(engine, history=False) as m:
        for name, text in SAMPLES:
            # Exact readout.py build_prompt choice layout and default system, no prefill.
            user = '\n'.join(['State:', text, '', 'Question: '+QUESTION, 'Options:']+
                [label+'. '+option for label, option in zip('ABC', OPTIONS)]+['Answer with the letter only.'])
            for arm in ('custom_tone', 'anyjev_exact_layout', 'anyjev_plus_assistant_prefill'):
                system, content = (SYSTEM, '当前文本：'+text) if arm=='custom_tone' else (DEFAULT_SYSTEM, user)
                req = m._binding.create_generation_request([[
                    m._binding.create_text_message('system', system),
                    m._binding.create_text_message('user', content)]], max_generate_length=1)
                if arm=='anyjev_plus_assistant_prefill':
                    # Intentionally a DISTINCT prompt, not claimed as AnyJev's default.
                    rendered = '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+content+'<|im_end|>\n<|im_start|>assistant\n我选'
                    req.requests = [m._binding.Request([m._binding.create_text_message('user', rendered)])]
                    req.apply_chat_template = False
                    req.add_generation_prompt = False
                t=time.perf_counter()
                r=m._runtime.score_choices(req,list('ABC'),True)
                elapsed=(time.perf_counter()-t)*1000
                full=np.array(r.full_logits,dtype=np.float64)
                prob=np.exp(full-full.max());prob/=prob.sum()
                restricted=np.exp(np.array(r.scores)-max(r.scores));restricted/=restricted.sum()
                ids=np.argsort(-full,kind='stable')[:5]
                ranks=[1+int(np.sum(full>full[i]))+int(np.sum(full[:i]==full[i])) for i in r.output_indices]
                top=[{'original_id':mapping[i], 'text':tok.decode([mapping[i]],skip_special_tokens=False),
                      'logit':float(full[i]), 'full_output_vocab_probability':float(prob[i])} for i in ids]
                row={'name':name,'text':text,'arm':arm,'label':'ABC'[int(np.argmax(r.scores))],
                     'raw_logits':dict(zip('ABC',r.scores)),
                     'restricted_option_softmax_not_calibrated':dict(zip('ABC',restricted.tolist())),
                     'label_full_vocab_mass':float(sum(prob[i] for i in r.output_indices)),
                     'label_full_vocab_probabilities':dict(zip('ABC',[float(prob[i]) for i in r.output_indices])),
                     'label_full_vocab_ranks':dict(zip('ABC',ranks)), 'top5':top,
                     'wall_ms_diagnostic_full_copy':elapsed, 'formatted_prompt':r.formatted_prompt}
                assert r.scores==[r.full_logits[i] for i in r.output_indices]
                rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k!='formatted_prompt'},ensure_ascii=False),flush=True)
    summaries={}
    for arm in sorted(set(r['arm'] for r in rows)):
        subset=[r for r in rows if r['arm']==arm]
        masses=[r['label_full_vocab_mass'] for r in subset]
        summaries[arm]={'n':len(subset),'mass_min':min(masses),'mass_median':float(np.median(masses)),
            'mass_max':max(masses),'top1_outside_ABC':sum(r['top5'][0]['original_id'] not in [32,33,34] for r in subset),
            'labels':{r['name']:r['label'] for r in subset}}
    out=ROOT.parent/'logs/tone_choices_format_mass.json'
    out.write_text(json.dumps({'method':'raw one-forward; exact AnyJev readout.py choice layout/default system vs separate optional assistant prefill; no L0',
        'output_vocab':35749,'original_vocab':151936,'denominator_warning':'full output vocabulary means reduced model 35749, not original full-vocabulary model',
        'question':QUESTION,'options':OPTIONS,'summary':summaries,'rows':rows},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summaries,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
