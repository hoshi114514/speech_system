#include "sensevoice/runner.h"
#include "sensevoice/trt_common.h"
#include "sensevoice/argmax.h"
#include "sensevoice/memory_trace.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
namespace sensevoice {
struct Runner::Impl {
 Logger logger;std::unique_ptr<nvinfer1::IRuntime> runtime;
 std::unique_ptr<nvinfer1::ICudaEngine> engine;std::unique_ptr<nvinfer1::IExecutionContext> context;
 Stream stream;std::map<std::string,DeviceBuffer> buffers;
 DeviceBuffer argmax_ids,argmax_status;std::vector<int> host_ids;
 std::vector<std::string> tokens;
 uint64_t inference_count=0;
 int blank=0,max_frames=512;std::string lengths_name,logits_name;
 Impl(const std::string& path,const FrontendConfig& f,const std::vector<std::string>& plugins):blank(f.blank_id){
  MemorySnapshot("runner_enter_after_stream_CUDA_init");
  LoadPlugins(plugins);InitBuiltinPlugins(logger);
  MemorySnapshot("plugins_loaded");
  runtime.reset(nvinfer1::createInferRuntime(logger));Require(bool(runtime),"Cannot create TensorRT runtime");
  MemorySnapshot("runtime_created");
  auto bytes=ReadBinary(path);
  MemorySnapshot("engine_file_read");
  engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));Require(bool(engine),"Engine deserialize failed");
  MemorySnapshot("engine_deserialized_file_buffer_alive");
  Require(engine->getNbOptimizationProfiles()==1,"Runner requires one optimization profile");
  context.reset(engine->createExecutionContext());Require(bool(context),"Cannot create execution context");
  MemorySnapshot("execution_context_created_file_buffer_alive");
  std::set<std::string> inputs;
  for(int i=0;i<engine->getNbIOTensors();++i){const char*n=engine->getIOTensorName(i);
   Require(engine->getTensorLocation(n)==nvinfer1::TensorLocation::kDEVICE,"Host IO tensors are unsupported");
   Require(engine->getTensorFormat(n)==nvinfer1::TensorFormat::kLINEAR,"Only linear IO tensors are supported");
   if(engine->getTensorIOMode(n)==nvinfer1::TensorIOMode::kINPUT)inputs.insert(n);
   else {auto shape=engine->getTensorShape(n);if(shape.nbDims==3){Require(logits_name.empty(),"Multiple rank3 outputs");logits_name=n;}else {Require(lengths_name.empty(),"Expected only logits and length outputs");lengths_name=n;}}
  }
  Require(inputs==std::set<std::string>{"speech","speech_lengths","language","textnorm"},"Engine input contract mismatch");
  Require(!logits_name.empty() && !lengths_name.empty(),"Missing logits/length output");
  Require(engine->getTensorDataType("speech")==nvinfer1::DataType::kFLOAT,"Expected FP32 speech input");
  for(const char*n:{"speech_lengths","language","textnorm"}){auto d=engine->getTensorShape(n);Require(engine->getTensorDataType(n)==nvinfer1::DataType::kINT32 && d.nbDims==1 && d.d[0]==1,"Expected INT32 [1] controls");}
  auto sd=engine->getTensorShape("speech");Require(sd.nbDims==3 && sd.d[0]==1 && sd.d[1]==-1 && sd.d[2]==560,"Expected speech [1,-1,560]");
  auto hi=engine->getProfileShape("speech",0,nvinfer1::OptProfileSelector::kMAX);max_frames=hi.d[1];Require(max_frames>0 && max_frames<=8192,"Invalid engine profile maximum");
  auto lt=engine->getTensorDataType(logits_name.c_str());Require(lt==nvinfer1::DataType::kFLOAT || lt==nvinfer1::DataType::kHALF || lt==nvinfer1::DataType::kBF16,"Logits must be float32/float16/bfloat16");
  std::cerr<<"[sensevoice] logits="<<Dtype(lt)<<" max_frames="<<max_frames<<'\n';
  auto ld=engine->getTensorShape(lengths_name.c_str());Require(engine->getTensorDataType(lengths_name.c_str())==nvinfer1::DataType::kINT32 && ld.nbDims==1 && ld.d[0]==1,"Output lengths must be INT32 [1]");
  Require(!f.vocab_file.empty(),"frontend.vocab_file is required for token lookup decoding");
  std::ifstream in(f.vocab_file);Require(bool(in),"Cannot open vocabulary");nlohmann::json j;in>>j;Require(j.is_array(),"Vocabulary must be a token string array");tokens=j.get<std::vector<std::string>>();Require(!tokens.empty(),"Empty vocabulary");
 }
};
Runner::Runner(const std::string&e,const FrontendConfig&f,const std::vector<std::string>&p):impl_(new Impl(e,f,p)){}
Runner::~Runner()=default;
uint64_t Runner::inference_count()const{return impl_->inference_count;}
int Runner::max_frames()const{return impl_->max_frames;}
Result Runner::Infer(const Features& f,int language,int textnorm){auto& x=*impl_;Result r;
 Require(language==3 && textnorm==15,"Only Chinese language=3/textnorm=15 is supported");if(f.frames==0)return r;
 Require(f.frames>0 && f.frames<=x.max_frames && f.bins==560 && f.data.size()==size_t(f.frames)*560,"Feature dimensions exceed engine profile");
 auto lo=x.engine->getProfileShape("speech",0,nvinfer1::OptProfileSelector::kMIN);Require(f.frames>=lo.d[1],"Feature frames below engine profile minimum");
 auto begin=std::chrono::steady_clock::now();Require(x.context->setInputShape("speech",nvinfer1::Dims3(1,f.frames,560)),"setInputShape failed");
 int32_t count=f.frames,lang=language,norm=textnorm;
 std::map<std::string,std::pair<const void*,size_t>> host={{"speech",{f.data.data(),f.data.size()*sizeof(float)}},{"speech_lengths",{&count,4}},{"language",{&lang,4}},{"textnorm",{&norm,4}}};
 for(const auto& p:host){auto& b=x.buffers[p.first];b.Resize(p.second.second);Require(x.context->setTensorAddress(p.first.c_str(),b.data),"setTensorAddress failed");CheckCuda(cudaMemcpyAsync(b.data,p.second.first,p.second.second,cudaMemcpyHostToDevice,x.stream));}
 Require(x.context->inferShapes(0,nullptr)==0,"Output shapes unresolved");
 for(const auto& n:{x.logits_name,x.lengths_name}){auto d=x.context->getTensorShape(n.c_str());auto&b=x.buffers[n];b.Resize(Volume(d)*ElementBytes(x.engine->getTensorDataType(n.c_str())));Require(x.context->setTensorAddress(n.c_str(),b.data),"Output address failed");}
 auto dims=x.context->getTensorShape(x.logits_name.c_str());Require(dims.nbDims==3 && dims.d[0]==1 && dims.d[1]>0 && dims.d[2]>0,"Expected logits [1,T,V]");
 auto dtype=x.engine->getTensorDataType(x.logits_name.c_str());
 Require(size_t(dims.d[2])==x.tokens.size(),"Vocabulary/logits dimension mismatch");
 Require(x.blank>=0 && x.blank<dims.d[2],"Invalid CTC blank id");
 int frames=int(dims.d[1]),vocab=int(dims.d[2]);
 x.argmax_ids.Resize(size_t(frames)*sizeof(int));x.argmax_status.Resize(sizeof(int));x.host_ids.resize(frames);
 int32_t length=0;int status=0;
 ++x.inference_count;
 Require(x.context->enqueueV3(x.stream),"enqueueV3 failed");
 int type=dtype==nvinfer1::DataType::kFLOAT?0:dtype==nvinfer1::DataType::kHALF?1:2;
 CheckCuda(LaunchArgmax(x.buffers[x.logits_name].data,type,frames,vocab,
   static_cast<const int*>(x.buffers[x.lengths_name].data),static_cast<int*>(x.argmax_ids.data),
   static_cast<int*>(x.argmax_status.data),x.stream));
 CheckCuda(cudaMemcpyAsync(&length,x.buffers[x.lengths_name].data,4,cudaMemcpyDeviceToHost,x.stream));
 CheckCuda(cudaMemcpyAsync(&status,x.argmax_status.data,sizeof(int),cudaMemcpyDeviceToHost,x.stream));
 CheckCuda(cudaMemcpyAsync(x.host_ids.data(),x.argmax_ids.data,size_t(frames)*sizeof(int),cudaMemcpyDeviceToHost,x.stream));
 CheckCuda(cudaStreamSynchronize(x.stream));
 r.inference_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
 Require(status==0,"Nonfinite logits or invalid output length from GPU argmax");
 Require(length>=0 && length<=frames,"Engine output length outside logits");
 r.output_frames=length;int previous=-1;
 for(int t=0;t<length;++t){int best=x.host_ids[t];Require(best>=0 && best<vocab,"Argmax token outside vocabulary");
  if(best!=x.blank && best!=previous)r.token_ids.push_back(best);
  previous=best;}
 // This deployment uses the exported token table, not a SentencePiece library.
 // Preserve raw CTC ids separately; omit model control tags only in display text.
 for(int id:r.token_ids){const auto& piece=x.tokens[id];if(piece.size()>=4 && piece.rfind("<|",0)==0 && piece.compare(piece.size()-2,2,"|>")==0)continue;r.text+=piece;}
 const std::string marker="\xe2\x96\x81";size_t pos=0;
 while((pos=r.text.find(marker,pos))!=std::string::npos){r.text.replace(pos,marker.size()," ");++pos;}
 auto first=r.text.find_first_not_of(' ');if(first==std::string::npos)r.text.clear();else {r.text.erase(0,first);auto last=r.text.find_last_not_of(' ');r.text.erase(last+1);}
 return r;
}
StreamingRecognizer::StreamingRecognizer(const std::string& engine,const FrontendConfig& frontend,
 const std::vector<std::string>& plugins,EndpointConfig endpoint,Emit emit)
 :frontend_(frontend),runner_(engine,frontend,plugins),emit_(std::move(emit)),
 endpoint_(endpoint,[this](Segment segment){Final(std::move(segment));}) {
 Require(bool(emit_),"Streaming callback is required");
}
StreamingRecognizer::StreamingRecognizer(const std::string& engine,const FrontendConfig& frontend,
 const std::vector<std::string>& plugins,EndpointConfig endpoint,StreamingConfig streaming,EventEmit emit)
 :frontend_(frontend),runner_(engine,frontend,plugins),event_emit_(std::move(emit)),streaming_(streaming),
 endpoint_(endpoint,[this](Segment segment){Final(std::move(segment));},
   [this](uint64_t start,const std::vector<int16_t>& samples){Partial(start,samples);}) {
 Require(bool(event_emit_) && (streaming_.partial || streaming_.event_driven),"Event callback requires partial or event-driven mode");
 Require(streaming_.partial_interval_ms>0 && streaming_.partial_interval_ms<=28000,
         "Partial interval must be in [1,28000] ms");
 interval_frames_=std::max(1,int(std::ceil(streaming_.partial_interval_ms/
                              (frontend.frame_shift_ms*frontend.lfr_n))));
 Require(frontend.dither==0,"Partial mode requires deterministic frontend dither=0");
 Require(endpoint.frame_ms==10,"Partial mode requires the fixed 10ms endpoint clock");
}
void StreamingRecognizer::Event(uint64_t start,size_t samples,Features features,bool final) {
 RecognitionEvent event;event.segment_id=segment_id_;event.revision=revision_++;
 event.start_sample=start;event.end_sample=start+samples;event.is_final=final;
 event.result=runner_.Infer(features,3,15);event.features=std::move(features);
 event_emit_(event);
}
void StreamingRecognizer::Final(Segment segment) {
 auto features=frontend_.Compute(segment.samples);
 if(streaming_.partial) Event(segment.start_sample,segment.samples.size(),std::move(features),true);
 else {auto result=runner_.Infer(features,3,15);emit_(segment,features,result);}
 ++segment_id_;revision_=0;last_partial_frames_=0;
}
void StreamingRecognizer::Partial(uint64_t start,const std::vector<int16_t>& samples) {
 if(!streaming_.partial || frontend_.StableFrames(samples.size())-last_partial_frames_<interval_frames_)return;
 auto features=frontend_.Compute(samples,false);
 if(features.frames-last_partial_frames_<interval_frames_)return;
 last_partial_frames_=features.frames;
 Event(start,samples.size(),std::move(features),false);
}
void StreamingRecognizer::Accept(const int16_t* pcm,size_t count){
 Require(pcm || count==0,"Null PCM input");
 if(!streaming_.event_driven){endpoint_.Accept(pcm,count);return;}
 Require(!finished_,"StreamingASR has finished");
 Require(count<=448000-pcm_.size(),"task exceeds 28 seconds; finish or cancel it");
 if(count)pcm_.insert(pcm_.end(),pcm,pcm+count);
}
RecognitionEvent StreamingRecognizer::Snapshot(uint64_t sample_end){
 Require(streaming_.event_driven,"Snapshot requires event-driven mode");
 Require(!finished_,"StreamingASR has finished");
 if(sample_end==UINT64_MAX)sample_end=pcm_.size();
 Require(sample_end<=pcm_.size(),"sample_end exceeds received PCM");
 auto found=snapshots_.find(sample_end);
 if(found!=snapshots_.end())return found->second;
 RecognitionEvent event;event.end_sample=sample_end;
 if(sample_end){
  event.revision=revision_++;
  std::vector<int16_t> prefix(pcm_.begin(),pcm_.begin()+sample_end);
  auto features=frontend_.Compute(prefix,true);
  event.result=runner_.Infer(features,3,15);
  event.features.frames=features.frames;event.features.bins=features.bins;
 }
 snapshots_.emplace(sample_end,event);
 return event;
}
void StreamingRecognizer::Finish(){
 if(!streaming_.event_driven){endpoint_.Finish();return;}
 if(finished_)return;
 auto event=Snapshot();finished_=true;
 // Empty input closes the task without an event or engine enqueue.
 if(!pcm_.empty()){event.is_final=true;event.revision=revision_++;event_emit_(event);}
}
void StreamingRecognizer::Reset(){
 endpoint_.Reset();segment_id_=revision_=0;last_partial_frames_=0;
 pcm_.clear();snapshots_.clear();finished_=false;
}
}
