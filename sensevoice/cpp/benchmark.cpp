// Persistent-model benchmark: load once, discard warmup, average repeated calls.
#include "sensevoice/args.h"
#include "sensevoice/frontend.h"
#include "sensevoice/runner.h"
#include "sensevoice/memory_trace.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <sys/resource.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {
using Clock=std::chrono::steady_clock;
double Seconds(const timeval& t){return t.tv_sec+t.tv_usec/1e6;}
double CpuSeconds(){rusage r{};if(getrusage(RUSAGE_SELF,&r))throw std::runtime_error("getrusage failed");return Seconds(r.ru_utime)+Seconds(r.ru_stime);}
double Mean(const std::vector<double>& x){return std::accumulate(x.begin(),x.end(),0.)/x.size();}
double Percentile(std::vector<double> x,double q){std::sort(x.begin(),x.end());return x[std::min(x.size()-1,size_t(std::ceil(q*x.size())-1))];}
}
int main(int argc,char** argv){try{
 using namespace sensevoice;
 MemorySnapshot("process_main_before_audio_CUDA");
 Args a(argc,argv,{"--engine","--frontend","--plugin","--wav","--warmup","--repeats"});
 int warmup=a.Integer("--warmup",1),repeats=a.Integer("--repeats",30);
 if(warmup<1||warmup>100||repeats<1||repeats>10000)throw std::runtime_error("Expected 1..100 warmup and 1..10000 repeats");
 auto conf=FrontendConfig::Load(a.Need("--frontend"));
 std::vector<int16_t> pcm;
 ReadWav(a.Need("--wav"),[&](const int16_t*p,size_t n){if(pcm.size()+n>16000*28)throw std::runtime_error("Benchmark WAV exceeds 28s");pcm.insert(pcm.end(),p,p+n);});
 double duration=pcm.size()/16000.;if(duration<=0)throw std::runtime_error("Empty audio");
 auto start=Clock::now();Frontend frontend(conf);auto features=frontend.Compute(pcm);
 double frontend_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
 start=Clock::now();Runner runner(a.Need("--engine"),conf,a.plugins);
 MemorySnapshot("runner_returned_file_buffer_freed");
 double init_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
 Result expected;
 for(int i=0;i<warmup;++i)expected=runner.Infer(features,3,15);
 MemorySnapshot("after_warmup");
#if defined(__GLIBC__)
 const char* trim=std::getenv("SENSEVOICE_MEMORY_TRIM_DIAGNOSTIC");
 if(trim && std::string(trim)=="1"){malloc_trim(0);MemorySnapshot("after_diagnostic_malloc_trim");}
#endif
 std::cerr<<"[benchmark] MEASURE_BEGIN\n"<<std::flush;
 std::vector<double> inference,whole_call,decode;
 double cpu_start=CpuSeconds();auto measured_start=Clock::now();
 for(int i=0;i<repeats;++i){
  auto begin=Clock::now();auto r=runner.Infer(features,3,15);
  double total_ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
  if(r.token_ids!=expected.token_ids)throw std::runtime_error("Repeated token results differ");
  inference.push_back(r.inference_ms);whole_call.push_back(total_ms);
  decode.push_back(std::max(0.,total_ms-r.inference_ms));
 }
 double measured_seconds=std::chrono::duration<double>(Clock::now()-measured_start).count();
 double cpu=CpuSeconds()-cpu_start;
 nlohmann::json result={
  {"measurement","persistent_CXX_runner_repeated_same_features"},{"audio_seconds",duration},
  {"warmup_calls_excluded",warmup},{"measured_calls",repeats},
  {"model_initialization_ms_excluded",init_ms},{"one_time_frontend_ms_excluded",frontend_ms},
  {"mean_inference_ms",Mean(inference)},{"p50_inference_ms",Percentile(inference,.5)},
  {"p95_inference_ms",Percentile(inference,.95)},
  {"average_inference_RTF",std::accumulate(inference.begin(),inference.end(),0.)/1000./(duration*repeats)},
  {"inference_scope","shape setup, reused device buffers, H2D, enqueueV3, GPU argmax/nonfinite check, token IDs/length/status D2H and synchronization; excludes frontend and CPU CTC/text decode"},
  {"argmax_backend","CUDA_256_threads_per_frame"},
  {"output_D2H_bytes_per_call",(features.frames+4)*sizeof(int)+2*sizeof(int)},
  {"pure_GPU_kernel_time_measured",false},
  {"mean_post_inference_CPU_decode_and_call_overhead_ms",Mean(decode)},
  {"mean_full_Infer_call_ms",Mean(whole_call)},
  {"average_Infer_including_decode_RTF",std::accumulate(whole_call.begin(),whole_call.end(),0.)/1000./(duration*repeats)},
  {"measured_loop_wall_seconds",measured_seconds},{"measured_loop_CPU_seconds",cpu},
  {"measured_loop_average_CPU_percent_one_core_basis",cpu/measured_seconds*100},
  {"frontend_recomputed_per_repeat",false},{"text",expected.text},
  {"tokens_identical_across_repeats",true},{"feature_frames",features.frames},
  {"caveat","Same-utterance steady-state diagnostic, not microphone realtime, all-length throughput or Jetson measurement"}
 };
 std::cout<<result.dump(2)<<'\n';return 0;
 }catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}
