#include "common.h"
#include <chrono>
struct Streaming {
 static constexpr int FIRST_TOKENS=20, NEXT_TOKENS=25, LOOKAHEAD=3;
 fs::path out;Mapped aux,voice;cudaStream_t stream{};Engine encoder,estimator,hift;Buffer mel,originalNoise;
 std::vector<int> prompt,history,pending;std::vector<float> historicalMel;std::vector<float> cacheMel,cacheSource,cacheSpeech;size_t offset=0,samples=0,index=0;std::ofstream joined, timing; bool firstTrace=true,warming=false,firstChunkStarted=false; J flowSteps; uint64_t generation=0;
 double lastFlowMs=0,lastHifiMs=0;
 Streaming(const fs::path&o,const NativeConfig& cfg):out(o),aux(cfg.file("aux_bin"),cfg.file("aux_json")),voice(cfg.file("voice_bin"),cfg.file("voice_json")),encoder(cfg.file("flow_encoder")),estimator(cfg.file("flow_estimator")),hift(cfg.file("hift_engine")){
  fs::create_directories(out);ck(cudaStreamCreate(&stream));prompt=voice.vec<int>("prompt_tokens");joined.open(out/"all.f32",std::ios::binary);timing.open(out/"timing.json");timing<<"[";
 }
 ~Streaming(){if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
    std::vector<float> speaker() {
        auto e=voice.vec<float>("embedding");
        require(e.size()==192,"Expected 192 speaker dimensions");
        double sum=0;
        for(float x:e)sum+=double(x)*x;
        float norm=std::max(float(std::sqrt(sum)),1e-12f);
        auto w=(const float*)aux.get("flow.spk_embed_affine_layer.weight"),b=(const float*)aux.get("flow.spk_embed_affine_layer.bias");
        std::vector<float>s(80);
        for(int i=0;i<80;i++) {
            float v=__half2float(__float2half(b[i]));
            for(int j=0;j<192;j++)v+=__half2float(__float2half(e[j]/norm))*__half2float(__float2half(w[i*192+j]));
            s[i]=__half2float(__float2half(v));
        }return s;
    }std::vector<float> synth(const std::vector<int>&tokens,int start,int history,int emit) {
        auto flowBegun=std::chrono::steady_clock::now();
        require(!tokens.empty(),"No speech tokens");
        require(history>=0&&history<=25&&historicalMel.size()==size_t(80*2*history),"Flow historical Mel/token alignment");
        auto all=prompt;
        all.insert(all.end(),tokens.begin(),tokens.end());
        int n=all.size(),frames=2*n,pframes=voice.shape("prompt_feat")[1],t=frames-pframes;
        require(n>=32&&n<=512,"Flow requires 32..512 total tokens, got "+std::to_string(n));
        require(frames>=64&&frames<=1024,"Estimator frame profile exceeded");
        auto table=(const float*)aux.get("flow.input_embedding.weight");
        std::vector<float>xs(n*512);
        for(int i=0;i<n;i++) {
            require(all[i]>=0&&all[i]<6561,"Invalid speech token");
            std::copy(table+all[i]*512,table+(all[i]+1)*512,xs.begin()+i*512);
        }encoder.input("xs", {
            1,n,512
        },xs,stream);
        encoder.shape("xs_lens", {
            1
        });
        require(encoder.dtype("xs_lens")==nvinfer1::DataType::kINT32,"Length dtype mismatch");
        encoder.buffer("xs_lens").upload(&n,4,stream);
        encoder.bind("xs_lens",encoder.buffer("xs_lens").p);
        encoder.run(stream);
        auto eo=encoder.onlyOutput();
        require(encoder.dtype(eo)==nvinfer1::DataType::kBF16,"Encoder must be BF16");
        auto noise=voice.vec<float>("flow_noise");
        require(voice.shape("flow_noise")==std::vector<int>( {
            1,80,15000
        }),"Flow noise shape mismatch");
        std::vector<float>x(80*frames),cond(80*frames,0);
        auto feat=voice.vec<float>("prompt_feat");
        for(int c=0;c<80;c++) {
            std::copy_n(noise.begin()+c*15000,pframes,x.begin()+c*frames);
            require(pframes+2*(start+int(tokens.size()))<=15000,"Global flow noise capacity exceeded");
            std::copy_n(noise.begin()+c*15000+pframes+2*start,frames-pframes,x.begin()+c*frames+pframes);
            for(int j=0;j<pframes;j++)cond[c*frames+j]=feat[j*80+c];
        }
        for(int c=0;c<80;c++)std::copy_n(historicalMel.begin()+c*2*history,2*history,cond.begin()+c*frames+pframes);
        // Audit the actual FP32 conditioning before engine dtype conversion.
        raw(out/("cond_"+std::to_string(index)+".f32"),cond);
        raw(out/("history_"+std::to_string(index)+".f32"),historicalMel);
        estimator.input("x", {
            1,80,frames
        },x,stream);
        estimator.input("mask", {
            1,1,frames
        },std::vector<float>(frames,1),stream);
        estimator.shape("mu", {
            1,80,frames
        });
        require(estimator.dtype("mu")==encoder.dtype(eo),"mu dtype mismatch");
        estimator.bind("mu",encoder.buffer(eo).p);
        auto sp=speaker();
        estimator.input("spks", {
            1,80
        },sp,stream);
        estimator.input("cond", {
            1,80,frames
        },cond,stream);
        // Audit the actual bound BF16 conditioning, not a second conversion.
        require(estimator.dtype("cond")==nvinfer1::DataType::kBF16,"Expected BF16 cond");
        std::vector<__nv_bfloat16> boundCond(cond.size());
        ck(cudaMemcpyAsync(boundCond.data(),estimator.buffer("cond").p,boundCond.size()*2,cudaMemcpyDeviceToHost,stream));ck(cudaStreamSynchronize(stream));
        {std::ofstream f(out/("cond_"+std::to_string(index)+".bf16"),std::ios::binary);f.write((char*)boundCond.data(),boundCond.size()*2);require(bool(f),"Bound cond audit write");}
        for(size_t j=0;j<cond.size();j++){auto expected=__float2bfloat16(cond[j]);require(std::memcmp(&expected,&boundCond[j],2)==0,"Bound cond conversion mismatch");}
        int estimatorCalls=0;
        // Retain original FP32 noise; only estimator x is quantized BF16 per step.
        // Full state stays FP32 between all updates, including prompt dimensions.
        flowSteps=J::array();
#ifndef FLOW_STEPS
#define FLOW_STEPS 4
#endif
        auto vo=estimator.onlyOutput();
        require(estimator.dtype("x")==nvinfer1::DataType::kBF16&&estimator.dtype(vo)==nvinfer1::DataType::kBF16,"Estimator must be BF16");
        for(int step=0;step<FLOW_STEPS;step++){
            float ts=1-std::cos(float(M_PI/2)*step/FLOW_STEPS);
            float te=step+1==FLOW_STEPS?1.f:1-std::cos(float(M_PI/2)*(step+1)/FLOW_STEPS);
            float dt=te-ts;
            estimator.input("x",{1,80,frames},x,stream);
            estimator.input("t",{1},{ts},stream);
            estimator.input("delta_t",{1},{dt},stream);
            estimator.run(stream);estimatorCalls++;
            std::vector<__nv_bfloat16> v(x.size());
            ck(cudaMemcpyAsync(v.data(),estimator.buffer(vo).p,v.size()*2,cudaMemcpyDeviceToHost,stream));ck(cudaStreamSynchronize(stream));
            for(size_t j=0;j<x.size();j++)x[j]+=dt*__bfloat162float(v[j]);
            flowSteps.push_back({{"step",step},{"t",ts},{"next_t",te},{"dt",dt}});
        }
        require(estimatorCalls==4&&FLOW_STEPS==4,"Expected exactly four estimator calls");
        lastFlowMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-flowBegun).count();
        std::vector<float> fullmel(80*t);
        for(int c=0;c<80;c++)std::copy_n(x.begin()+c*frames+pframes,t,fullmel.begin()+c*t);
        std::vector<float> result(80*emit*2);
        for(int c=0;c<80;c++)std::copy_n(fullmel.begin()+c*t+history*2,emit*2,result.begin()+c*emit*2);
        raw(out/("fresh_"+std::to_string(index)+".f32"),result);
        return result;
 }
 static float randomAt(uint64_t index){auto mix=[](uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);};double u=(double(mix(index*2)>>11)+0.5)/9007199254740992.;double v=(double(mix(index*2+1)>>11)+0.5)/9007199254740992.;return float(std::sqrt(-2*std::log(u))*std::cos(2*M_PI*v));}
 void chunk(int count,bool final){
  auto begun=std::chrono::steady_clock::now();
  int h=history.size();
  std::vector<int> window=history;
  window.insert(window.end(),pending.begin(),pending.begin()+std::min(int(pending.size()),count+LOOKAHEAD));
  int start=int(offset)-h;
  if(!warming&&offset==0&&!firstChunkStarted){
   firstChunkStarted=true;
   J event={{"generation",generation},{"type","first_chunk_started"},{"index",index},
            {"token_start",offset},{"new_tokens",count},{"lookahead",window.size()-h-count},
            {"reason","first_acoustic_chunk"}};
   auto line=event.dump()+"\n";
   require(write(3,line.data(),line.size())==ssize_t(line.size()),"First-chunk event write failed");
  }
  auto fresh=synth(window,start,h,count);// Append ONLY newly emitted Flow Mel before any HiFT overlap assembly.
  int keep=std::min(25,h+count),oldFrames=2*h,newFrames=2*count,totalFrames=oldFrames+newFrames;
  std::vector<float> nextHistory(80*2*keep);
  for(int c=0;c<80;c++)for(int j=0;j<2*keep;j++){int k=totalFrames-2*keep+j;nextHistory[c*2*keep+j]=k<oldFrames?historicalMel[c*oldFrames+k]:fresh[c*newFrames+k-oldFrames];}
  historicalMel.swap(nextHistory);
  int frames=2*count+(cacheMel.empty()?0:8);std::vector<float> m(80*frames);
  for(int c=0;c<80;c++){auto dest=m.begin()+c*frames;if(!cacheMel.empty())dest=std::copy_n(cacheMel.begin()+c*8,8,dest);std::copy_n(fresh.begin()+c*2*count,2*count,dest);}
  raw(out/("mel_"+std::to_string(index)+".f32"),m);
  std::vector<float> phase(9,0),noise(size_t(frames)*480*9),cache(frames*480,0);int cached=cacheSource.size();std::copy(cacheSource.begin(),cacheSource.end(),cache.begin());
  int64_t absolute=int64_t(offset)*960-(cached?3840:0);require(absolute>=0,"Negative HiFT absolute position");
  auto hifiBegun=std::chrono::steady_clock::now();
  for(size_t i=0;i<noise.size();i++)noise[i]=randomAt(uint64_t(absolute)*9+i);
  hift.input("mel",{1,80,frames},m,stream);hift.input("phase_random",{1,9},phase,stream);hift.input("noise_random",{1,frames*480,9},noise,stream);hift.input("cache_source",{1,1,frames*480},cache,stream);hift.shape("cache_samples",{1});hift.buffer("cache_samples").upload(&cached,4,stream);hift.bind("cache_samples",hift.buffer("cache_samples").p);hift.run(stream);
  auto wave=hift.read("waveform",stream),source=hift.read("source",stream);for(int i=0;i<cached;i++)require(source[i]==cacheSource[i],"Source cache not preserved exactly");
  lastHifiMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-hifiBegun).count();
  raw(out/("source_"+std::to_string(index)+".f32"),source);
  if(cached)for(int i=0;i<3840;i++){double a=0.54-0.46*std::cos(2*M_PI*i/7679.);double b=0.54-0.46*std::cos(2*M_PI*(i+3840)/7679.);wave[i]=float(wave[i]*a+cacheSpeech[i]*b);}
  if(!final){cacheMel.resize(80*8);for(int c=0;c<80;c++)std::copy_n(m.begin()+c*frames+frames-8,8,cacheMel.begin()+c*8);cacheSource.assign(source.end()-3840,source.end());cacheSpeech.assign(wave.end()-3840,wave.end());wave.resize(wave.size()-3840);}
  double sum=0;for(float v:wave){require(std::isfinite(v),"Nonfinite wave");sum+=double(v)*v;}raw(out/("chunk_"+std::to_string(index)+".f32"),wave);wav(out/("chunk_"+std::to_string(index)+".wav"),wave);joined.write((char*)wave.data(),wave.size()*4);joined.flush();
  J row={{"generation",generation},{"type","pcm_chunk"},{"estimator_calls",FLOW_STEPS},{"encoder_calls",1},{"flow_steps",flowSteps},{"flow_ms",lastFlowMs},{"hifi_ms",lastHifiMs},{"duration_seconds",wave.size()/24000.0},{"pcm_includes_file_write",true},{"index",index},{"token_start",offset},{"new_tokens",count},{"history_start",start},{"history_tokens",h},{"window_tokens",window},{"prompt_tokens",prompt.size()},{"prompt_frames",voice.shape("prompt_feat")[1]},{"lookahead",window.size()-h-count},{"mel_frames",frames},{"cached_source_samples",cached},{"source_overlap_exact",true},{"sample_start",samples},{"samples",wave.size()},{"final",final},{"rms",wave.empty()?0:std::sqrt(sum/wave.size())},{"elapsed_ms",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begun).count()}};
  if(!firstTrace)timing<<",";firstTrace=false;timing<<row.dump();timing.flush();auto line=row.dump()+"\n";if(!warming)require(write(3,line.data(),line.size())==ssize_t(line.size()),"Acoustic event write failed");samples+=wave.size();offset+=count;index++;
  history.insert(history.end(),pending.begin(),pending.begin()+count);if(history.size()>25)history.erase(history.begin(),history.end()-25);pending.erase(pending.begin(),pending.begin()+count);
 }
 void reset(const fs::path& directory,uint64_t g){joined.close();timing.close();out=directory;fs::create_directories(out);generation=g;pending.clear();history.clear();historicalMel.clear();cacheMel.clear();cacheSource.clear();cacheSpeech.clear();offset=samples=index=0;firstTrace=true;firstChunkStarted=false;joined.open(out/"all.f32",std::ios::binary|std::ios::trunc);timing.open(out/"timing.json",std::ios::trunc);timing<<"[";}
 void warmup(){warming=true;auto original=out;out=original/"warmup";fs::create_directories(out);pending.assign(FIRST_TOKENS+LOOKAHEAD,0);chunk(FIRST_TOKENS,false);pending.assign(NEXT_TOKENS+LOOKAHEAD,0);chunk(NEXT_TOKENS,false);pending.clear();history.clear();historicalMel.clear();cacheMel.clear();cacheSource.clear();cacheSpeech.clear();offset=samples=index=0;firstTrace=true;out=original;joined.close();timing.close();joined.open(out/"all.f32",std::ios::binary|std::ios::trunc);timing.open(out/"timing.json",std::ios::trunc);timing<<"[";warming=false;}
 void append(const std::vector<int>&v){for(int id:v){require(id>=0&&id<6561,"Invalid speech token");pending.push_back(id);if(offset==0&&pending.size()>=FIRST_TOKENS+LOOKAHEAD)chunk(FIRST_TOKENS,false);else if(offset>0&&pending.size()>=NEXT_TOKENS+LOOKAHEAD)chunk(NEXT_TOKENS,false);}}
 void finish(){while(pending.size()>25)chunk(25,false);if(!pending.empty())chunk(pending.size(),true);else if(!cacheSpeech.empty()){raw(out/"flush.f32",cacheSpeech);wav(out/("chunk_"+std::to_string(index)+".wav"),cacheSpeech);raw(out/("chunk_"+std::to_string(index)+".f32"),cacheSpeech);joined.write((char*)cacheSpeech.data(),cacheSpeech.size()*4);J row={{"type","pcm_chunk"},{"generation",generation},{"index",index},{"sample_start",samples},{"samples",cacheSpeech.size()},{"final",true}};auto line=row.dump()+"\n";if(!warming)require(write(3,line.data(),line.size())==ssize_t(line.size()),"flush event");index++;samples+=cacheSpeech.size();}require(samples==offset*960,"Final sample count mismatch");joined.close();timing<<"]";timing.close();std::ifstream f(out/"all.f32",std::ios::binary);std::ofstream wf(out/"all.wav",std::ios::binary);auto u16=[&](uint16_t x){wf.put(x&255);wf.put(x>>8);};auto u32=[&](uint32_t x){u16(x&65535);u16(x>>16);};require(samples<(UINT32_MAX-36)/2,"WAV length limit exceeded");wf.write("RIFF",4);u32(36+samples*2);wf.write("WAVEfmt ",8);u32(16);u16(1);u16(1);u32(24000);u32(48000);u16(2);u16(16);wf.write("data",4);u32(samples*2);float value;while(f.read((char*)&value,4))u16(int16_t(std::lrint(std::clamp(value,-1.f,1.f)*32767)));require(bool(wf),"Combined WAV write failed");std::ofstream(out/"complete.json")<<J({{"tokens",offset},{"samples",samples},{"sample_rate",24000},{"complete",true}}).dump(2);}
};

int main(int argc,char**argv){dup2(1,3);dup2(2,1);try{
 require(argc==4,"Usage: acoustic OUTPUT CONFIG REPO_ROOT"); NativeConfig cfg(argv[2],argv[3]); Streaming s(argv[1],cfg); s.warmup();
 auto emit=[&](J j){j["generation"]=s.generation;j["pid"]=getpid();auto line=j.dump()+"\n";require(write(3,line.data(),line.size())==ssize_t(line.size()),"event write");};
 emit({{"type","global_ready"},{"engine_loads",Engine::engineLoads},{"context_creates",Engine::contextCreates},{"warmups",1}});std::string line;
 while(std::getline(std::cin,line)){auto j=J::parse(line);auto op=j.at("op").get<std::string>();auto g=j.at("generation").get<uint64_t>();
 if(op=="session_start"){s.reset(j.at("directory").get<std::string>(),g);emit({{"type","ready"},{"engine_loads",Engine::engineLoads},{"context_creates",Engine::contextCreates}});continue;}if(g!=s.generation)continue;
 if(op=="cancel"){s.joined.close();s.timing.close();s.pending.clear();emit({{"type","cancelled"}});}
 else if(op=="tokens")s.append(j.at("tokens").get<std::vector<int>>());
 else if(op=="text_end"){s.finish();emit({{"type","done"},{"samples",s.samples},{"generated_tokens",s.offset}});}
 }return 0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
