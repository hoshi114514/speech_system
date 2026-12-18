import sys, importlib.util, json, time
if __name__ == '__main__' and (len(sys.argv) != 2 or sys.argv[1] != 'export'):
 raise SystemExit('Offline export only: use export_hift.py export with COSYVOICE_DEV_REPO. For existing ONNX use tools/build_onnx.py hift --onnx INPUT --output NEW_ENGINE (no Torch/checkpoint).')
from pathlib import Path
import torch
import tensorrt as trt
import os
import hift_export_support as full
OUT=Path(os.environ.get('COSYVOICE_EXPORT_DIR', full.OUT))
OUT.mkdir(parents=True,exist_ok=True)
class CachedHiFT(full.FullHiFT):
 def forward(self,mel,phase_random,noise_random,cache_source,cache_samples):
  f0=self.model.f0_predictor(mel)
  source=self.source(f0,phase_random,noise_random)
  source=torch.where(torch.arange(source.shape[2],device=source.device)[None,None,:]<cache_samples.reshape(1,1,1),cache_source,source)
  old_stft,old_istft=self.model._stft,self.model._istft
  self.model._stft,self.model._istft=self.transforms.stft,self.transforms.istft
  wave=self.model.decode(mel,source)
  self.model._stft,self.model._istft=old_stft,old_istft
  return wave,f0,source
if __name__=='__main__':
 torch.set_num_threads(4);torch.cuda.set_device(0)
 if sys.argv[1]=='export':
  if (OUT/'hift_cached.onnx').exists(): raise FileExistsError('Use a new COSYVOICE_EXPORT_DIR; refusing to overwrite ONNX')
  model=full.base.load_model(); net=CachedHiFT(model).eval()
  with torch.inference_mode():
   inputs,_=full.fixture(model,58)
   cache=torch.zeros(1,1,58*480,device='cuda'); length=torch.tensor([3840],dtype=torch.int32,device='cuda')
   torch.onnx.export(net,(*inputs,cache,length),str(OUT/'hift_cached.onnx'),opset_version=17,input_names=['mel','phase_random','noise_random','cache_source','cache_samples'],output_names=['waveform','f0','source'],dynamic_axes={'mel':{2:'frames'},'noise_random':{1:'samples'},'cache_source':{2:'samples'},'waveform':{1:'samples'},'f0':{1:'frames'},'source':{2:'samples'}})
  print('EXPORT_OK',flush=True)
 else:
  if (OUT/'hift_cached_fp32.engine').exists(): raise FileExistsError('Use a new COSYVOICE_EXPORT_DIR; refusing to overwrite engine')
  log=trt.Logger(trt.Logger.WARNING);builder=trt.Builder(log);builder.max_threads=4
  network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH));parser=trt.OnnxParser(network,log)
  assert parser.parse((OUT/'hift_cached.onnx').read_bytes()),[str(parser.get_error(i)) for i in range(parser.num_errors)]
  config=builder.create_builder_config();config.clear_flag(trt.BuilderFlag.TF32);config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30);config.builder_optimization_level=2
  p=builder.create_optimization_profile()
  p.set_shape('mel',(1,80,2),(1,80,58),(1,80,58));p.set_shape('noise_random',(1,960,9),(1,27840,9),(1,27840,9));p.set_shape('cache_source',(1,1,960),(1,1,27840),(1,1,27840));p.set_shape('phase_random',(1,9),(1,9),(1,9));p.set_shape('cache_samples',(1,),(1,),(1,));config.add_optimization_profile(p)
  start=time.time();engine=builder.build_serialized_network(network,config);assert engine is not None
  (OUT/'hift_cached_fp32.engine').write_bytes(bytes(engine));(OUT/'build.json').write_text(json.dumps({'seconds':time.time()-start,'bytes':len(bytes(engine)),'trt':trt.__version__,'fp16':False,'tf32':False,'mel_profile':[2,58,58]}));print('BUILD_OK',flush=True)
