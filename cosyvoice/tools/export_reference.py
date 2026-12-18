#!/usr/bin/env python3
"""Offline only: export cached fixed voice and exact Flow/HiFT reference tensors."""
import sys, json, importlib.util, os, argparse
from pathlib import Path
import torch
import numpy as np
if not os.environ.get('COSYVOICE_DEV_REPO'):
    raise RuntimeError('Offline export requires COSYVOICE_DEV_REPO pointing to the full development repository')
ROOT = Path(os.environ['COSYVOICE_DEV_REPO']).expanduser().resolve()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prompt-cache',type=Path,required=True)
args=parser.parse_args()
MODEL=Path(os.environ.get('COSYVOICE_MODEL_DIR',ROOT/'pretrain_models/CosyVoice2-0.5B-MeanFlow-W4A16-DSpark3'))
OUT=Path(os.environ.get('COSYVOICE_REFERENCE_DIR',MODEL/'native/reference'))
OUT.mkdir(parents=True,exist_ok=True)
if any((OUT/f).exists() for f in ('voice.bin','voice.json','tokenizer.json')): raise FileExistsError('Use a new COSYVOICE_REFERENCE_DIR; refusing to overwrite reference')
sys.path[:0] = [str(ROOT), str(ROOT/'third_party/Matcha-TTS'), str(ROOT/'benchmark')]
from cosyvoice.cli.edge_meanflow import _SplitMeanFlow
from cosyvoice.cli.model import load_edge_aux_bin
from benchmark.meanflow_trt_runtime import SplitMeanFlowTensorRT, install_split_meanflow_inference
from hyperpyyaml import resolve_references
from ruamel.yaml import YAML

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
cache=torch.load(args.prompt_cache, map_location='cpu',weights_only=True)
print('cache', {k: list(v.shape) for k,v in cache.items() if isinstance(v,torch.Tensor)},flush=True)
with (MODEL/'cosyvoice2.yaml').open() as f: config=YAML().load(resolve_references(f))
tensors,mapping=load_edge_aux_bin(str(MODEL/'cosyvoice_edge_aux.bin'))
flow=_SplitMeanFlow(tensors,config['flow'],torch.device('cuda')).cuda().eval()
engines=SplitMeanFlowTensorRT(MODEL/'trt/flow.encoder.bf16.engine',MODEL/'trt/meanflow.estimator.bf16.engine')
install_split_meanflow_inference(flow,engines)
import hift_export_support as full
hift=full.load_model()
from transformers import AutoTokenizer, Qwen2TokenizerFast
tokenizer=AutoTokenizer.from_pretrained(MODEL/'CosyVoice-BlankEN',local_files_only=True)
Qwen2TokenizerFast.from_pretrained(MODEL/'CosyVoice-BlankEN',local_files_only=True,from_slow=True).backend_tokenizer.save(str(OUT/'tokenizer.json'))
texts=['你好，这是 CosyVoice2 MeanFlow 在 Jetson Orin Nano 上的系统性能测试。','今天天气很好，我们一起去公园散步，看看路边盛开的花朵，也听听树上的鸟儿歌唱。']
index={}
blob=bytearray()
def save(name,t,dtype='float32'):
 a=t.detach().cpu().contiguous().numpy().astype({'float32':'<f4','int32':'<i4'}[dtype]); offset=len(blob);blob.extend(a.tobytes());index[name]={'shape':list(a.shape),'dtype':dtype,'offset':offset,'nbytes':a.nbytes}
with torch.inference_mode():
 for name,key in [('prompt_tokens','speech_token'),('prompt_feat','speech_feat'),('embedding','embedding')]:save(name,cache[key],'int32' if 'tokens' in name else 'float32')
 save('prompt_text',torch.tensor(tokenizer.encode('希望你以后能够做的比我还好呦。',add_special_tokens=False)),'int32')
 save('flow_noise',flow.decoder.rand_noise)
 token=cache['speech_token'].cuda(); pf=cache['speech_feat'].cuda(); emb=cache['embedding'].cuda()
 # Exact production token2wav's autocast context is deliberate.
 with torch.cuda.amp.autocast(True):
  mel,_=flow.inference(token,torch.tensor([token.shape[1]],device='cuda'),token,torch.tensor([token.shape[1]],device='cuda'),pf,torch.tensor([pf.shape[1]],device='cuda'),emb,False,True)
  spks=flow.spk_embed_affine_layer(torch.nn.functional.normalize(emb,dim=1))
 save('reference_spks',spks.float());save('reference_mel',mel.float());save('recorded_tokens',token,'int32')
 draws=[];orig_rand,orig_randn=torch.rand,torch.randn_like
 def rand(*a,**kw):
  v=orig_rand(*a,**kw);draws.append(v.clone());return v
 def randn(*a,**kw):
  v=orig_randn(*a,**kw);draws.append(v.clone());return v
 torch.manual_seed(12345);torch.rand,torch.randn_like=rand,randn
 try: wave,_=hift.inference(mel.float())
 finally:torch.rand,torch.randn_like=orig_rand,orig_randn
 save('phase_random',draws[0]);save('noise_random',draws[1]);save('reference_waveform',wave)
for i,text in enumerate(texts):save('text_ids_'+str(i),torch.tensor(tokenizer.encode(text,add_special_tokens=False)),'int32')
(OUT/'voice.bin').write_bytes(blob)
(OUT/'voice.json').write_text(json.dumps({'tensors':index,'texts':texts,'prompt_text':'希望你以后能够做的比我还好呦。'},ensure_ascii=False,indent=2))
print('EXPORTED',OUT, 'mel',list(mel.shape),'bytes',len(blob),flush=True)
