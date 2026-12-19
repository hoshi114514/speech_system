"""Build one diagnostic subgraph. Parent process enforces a per-case timeout."""
import argparse
import ctypes
import json
import time
from pathlib import Path
import tensorrt as trt


class Logger(trt.ILogger):
    def __init__(self): super().__init__(); self.errors=[]
    def log(self,severity,message):
        if severity <= trt.ILogger.Severity.ERROR:self.errors.append(str(message))
        if severity <= trt.ILogger.Severity.WARNING:print(str(message),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx',type=Path,required=True)
    p.add_argument('--plugin',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fixed-frames',type=int)
    p.add_argument('--optimization-level',type=int,default=0)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    lib=ctypes.CDLL(str(args.plugin.resolve()),mode=ctypes.RTLD_GLOBAL)
    log=Logger();builder=trt.Builder(log);builder.max_threads=4
    net=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser=trt.OnnxParser(net,log);start=time.monotonic()
    if not parser.parse_from_file(str(args.onnx.resolve())):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    parsed=time.monotonic()-start
    config=builder.create_builder_config();config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,256*1024**2)
    config.builder_optimization_level=args.optimization_level;config.max_aux_streams=0
    config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    profile=builder.create_optimization_profile()
    for i in range(net.num_inputs):
        t=net.get_input(i); shape=list(t.shape)
        if t.is_shape_tensor:raise ValueError('Unplanned shape tensor input')
        if -1 not in shape:continue
        # Prefixes include four query frames internally. Block activations and
        # masks already include them, so use identical length for every cut input.
        values=[args.fixed_frames]*3 if args.fixed_frames else [8,128,480]
        sizes=[tuple(v if d<0 else d for d in shape) for v in values]
        profile.set_shape(t.name,*sizes)
    if not profile or config.add_optimization_profile(profile)<0:raise ValueError('Bad profile')
    result={'status':'building','parse_seconds':parsed,'nodes_after_parse':net.num_layers,
            'fixed_frames':args.fixed_frames,'optimization_level':args.optimization_level}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    start=time.monotonic();plan=builder.build_serialized_network(net,config)
    result.update(build_seconds=time.monotonic()-start,errors=log.errors)
    if plan is None:result['status']='failed'
    else:
        engine_path=args.output.with_suffix('.engine');engine_path.write_bytes(bytes(plan))
        runtime=trt.Runtime(log);engine=runtime.deserialize_cuda_engine(plan)
        if engine is None:raise RuntimeError('Deserialization failed')
        result.update(status='built',engine_bytes=len(bytes(plan)),execution_memory_bytes=engine.device_memory_size_v2)
        inspector=engine.create_engine_inspector()
        args.output.with_suffix('.inspector.json').write_text(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if plan is None:raise SystemExit(1)


if __name__=='__main__':main()
