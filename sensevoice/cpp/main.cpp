#include "sensevoice/args.h"
#include "sensevoice/frontend.h"
#include "sensevoice/runner.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace sensevoice;
int main(int argc,char**argv){try{
 if(argc==1){std::cerr<<"sensevoice-run --engine PLAN --frontend frontend.json (--wav WAV | --manifest JSONL | --stdin-pcm 1) [--endpoint 0|1] [--partial 0|1] [--partial-interval-ms 240] [--chunk-samples 1600] [--language 3] [--textnorm 15] [--plugin LIB]\n";return 2;}
 Args a(argc,argv,{"--engine","--frontend","--wav","--manifest","--stdin-pcm","--endpoint","--chunk-samples","--language","--textnorm","--plugin","--rms-threshold","--silence-ms","--min-speech-ms","--preroll-ms","--max-segment-ms","--partial","--partial-interval-ms"});
 auto config=FrontendConfig::Load(a.Need("--frontend"));
 int sources=int(a.Has("--wav"))+int(a.Has("--manifest"))+int(a.Has("--stdin-pcm"));if(sources!=1)throw std::runtime_error("Choose exactly one audio source");
 bool streaming=a.Has("--stdin-pcm");if(streaming && a.Integer("--stdin-pcm",0)!=1)throw std::runtime_error("--stdin-pcm requires 1");
 int endpoint=a.Integer("--endpoint",streaming?1:0),chunk=a.Integer("--chunk-samples",1600);
 if((endpoint!=0 && endpoint!=1) || chunk<1 || chunk>480000 || (streaming && !endpoint))throw std::runtime_error("Invalid endpoint/chunk; stdin requires endpoint");
 StreamingConfig sc;int partial=a.Integer("--partial",0);sc.partial=partial==1;sc.partial_interval_ms=a.Integer("--partial-interval-ms",240);
 if((partial!=0 && partial!=1) || sc.partial_interval_ms<1 || sc.partial_interval_ms>28000 || (sc.partial && !endpoint))throw std::runtime_error("Invalid partial configuration; partial mode requires --endpoint 1");
 int language=a.Integer("--language",3),textnorm=a.Integer("--textnorm",15);
 if(language!=3 || textnorm!=15)throw std::runtime_error("Only Chinese language=3/textnorm=15 is supported");
 EndpointConfig ec;ec.rms_threshold=a.Float("--rms-threshold",200);ec.silence_ms=a.Integer("--silence-ms",600);ec.min_speech_ms=a.Integer("--min-speech-ms",100);ec.preroll_ms=a.Integer("--preroll-ms",200);ec.max_segment_ms=a.Integer("--max-segment-ms",28000);
 std::unique_ptr<Frontend> offline_frontend;
 std::unique_ptr<Runner> offline_runner;
 if(!endpoint){offline_frontend=std::make_unique<Frontend>(config);offline_runner=std::make_unique<Runner>(a.Need("--engine"),config,a.plugins);}
 auto process=[&](const std::string& id,const std::string& path,bool stdin_audio){
  uint64_t index=0;
  auto emit=[&](const Segment& segment,const Features& features,const Result& result){
   nlohmann::json j={{"id",id},{"segment",index++},{"start_sample",segment.start_sample},{"end_sample",segment.start_sample+segment.samples.size()},{"start_ms",segment.start_sample/16.0},{"end_ms",(segment.start_sample+segment.samples.size())/16.0},{"text",result.text},{"token_ids",result.token_ids},{"feature_frames",features.frames},{"output_frames",result.output_frames},{"inference_ms",result.inference_ms}};
   std::cout<<j.dump()<<'\n';std::cout.flush();if(!std::cout)throw std::runtime_error("JSONL output failure");
  };
  if(endpoint){
   auto events=[&](const RecognitionEvent& event){
    nlohmann::json j={{"id",id},{"segment",event.segment_id},{"revision",event.revision},{"is_final",event.is_final},{"start_sample",event.start_sample},{"end_sample",event.end_sample},{"start_ms",event.start_sample/16.0},{"end_ms",event.end_sample/16.0},{"text",event.result.text},{"token_ids",event.result.token_ids},{"feature_frames",event.features.frames},{"output_frames",event.result.output_frames},{"inference_ms",event.result.inference_ms}};
    std::cout<<j.dump()<<'\n';std::cout.flush();if(!std::cout)throw std::runtime_error("JSONL output failure");
   };
   std::unique_ptr<StreamingRecognizer> recognizer;
   if(sc.partial)recognizer=std::make_unique<StreamingRecognizer>(a.Need("--engine"),config,a.plugins,ec,sc,events);
   else recognizer=std::make_unique<StreamingRecognizer>(a.Need("--engine"),config,a.plugins,ec,emit);
   auto accept=[&](const int16_t*p,size_t n){recognizer->Accept(p,n);};if(stdin_audio)ReadPcmStdin(accept,chunk);else ReadWav(path,accept,chunk);recognizer->Finish();
  }
  else {Segment all;ReadWav(path,[&](const int16_t*p,size_t n){if(all.samples.size()+n>16000*31)throw std::runtime_error("Offline WAV exceeds 31 seconds: use --endpoint 1");all.samples.insert(all.samples.end(),p,p+n);},chunk);auto features=offline_frontend->Compute(all.samples);auto result=offline_runner->Infer(features,language,textnorm);emit(all,features,result);}
 };
 if(streaming)process("stdin","",true);
 else if(a.Has("--wav"))process(std::filesystem::path(a.Get("--wav")).stem().string(),a.Get("--wav"),false);
 else {
  std::string manifest=a.Get("--manifest");std::ifstream in(manifest);if(!in)throw std::runtime_error("Cannot open manifest");
  size_t line_number=0;
  // Character-by-character bounded line reader avoids unbounded getline allocations.
  for(;;){std::string line;char c;while(in.get(c) && c!='\n'){if(line.size()>=1024*1024)throw std::runtime_error("Manifest line exceeds 1MiB");line.push_back(c);}if(line.empty() && !in)break;++line_number;if(line.empty())continue;
   auto j=nlohmann::json::parse(line);std::string wav=j.at("wav").get<std::string>();auto p=std::filesystem::path(wav);if(p.is_relative())p=std::filesystem::path(manifest).parent_path()/p;
   process(j.value("id",std::to_string(line_number)),p.string(),false);
  }if(in.bad())throw std::runtime_error("Manifest read error");
 }
 return 0;
 }catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}
