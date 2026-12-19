#include "sensevoice/frontend.h"
#include <cmath>
#include <fstream>
#include <cstring>
#include <iostream>
#include <stdexcept>
using namespace sensevoice;
void Check(bool b,const char*m){if(!b)throw std::runtime_error(m);}
std::vector<Segment> Run(const std::vector<int16_t>&p,size_t chunk,EndpointConfig c={}){
 std::vector<Segment> out;Endpoint e(c,[&](Segment s){out.push_back(std::move(s));});
 for(size_t i=0;i<p.size();i+=chunk)e.Accept(p.data()+i,std::min(chunk,p.size()-i));e.Finish();e.Finish();return out;
}
int main(int argc,char**argv){try{
 if(argc==5 && std::strcmp(argv[1],"--dump-features")==0){
  Frontend f(FrontendConfig::Load(argv[2]));std::vector<int16_t> pcm;
  ReadWav(argv[3],[&](const int16_t*p,size_t n){Check(pcm.size()+n<=16000*31,"Dump WAV exceeds 31 seconds");pcm.insert(pcm.end(),p,p+n);});
  auto features=f.Compute(pcm);std::ofstream out(argv[4],std::ios::binary);
  Check(bool(out.write(reinterpret_cast<const char*>(features.data.data()),features.data.size()*sizeof(float))),"Feature dump write failed");
  std::cout<<"{\"frames\":"<<features.frames<<",\"bins\":"<<features.bins<<"}\n";return 0;
 }
 if(argc>1){FrontendConfig cmvn;cmvn.cmvn_file=argv[1];Frontend parsed(cmvn);Check(parsed.Compute(std::vector<int16_t>(16000,1000)).frames==17,"Real CMVN failed");}
 std::vector<int16_t> p(16000*3+17);for(size_t i=6000;i<22000;++i)p[i]=1200;
 auto ref=Run(p,1);Check(ref.size()==1,"Expected one speech segment");
 for(size_t chunk:{7,160,161,1600,10000}){auto q=Run(p,chunk);Check(q.size()==ref.size(),"Chunk-dependent segment count");for(size_t i=0;i<q.size();++i)Check(q[i].start_sample==ref[i].start_sample && q[i].samples==ref[i].samples,"Chunk-dependent boundary/content");}
 Check(Run(std::vector<int16_t>(32000),137).empty(),"Silence emitted");
 std::vector<int16_t> tail(3201,1400);auto t=Run(tail,333);Check(t.size()==1 && t[0].samples.size()==tail.size(),"Final partial frame lost");
 EndpointConfig cap;cap.max_segment_ms=101;cap.min_speech_ms=0;cap.preroll_ms=0;
 auto split=Run(std::vector<int16_t>(10000,1200),77,cap);size_t total=0;uint64_t end=0;
 for(const auto&s:split){Check(s.samples.size()<=1616,"Segment cap exceeded");Check(s.start_sample==end,"Split discontinuity");end+=s.samples.size();total+=s.samples.size();}Check(total==10000,"Split dropped samples");
 Frontend f(FrontendConfig{});Check(f.Compute({}).frames==0,"Empty frontend input");
 std::vector<int16_t> tone(16000);for(size_t i=0;i<tone.size();++i)tone[i]=int16_t(2000*std::sin(2*3.141592653589793*440*i/16000));
 auto a=f.Compute(tone),b=f.Compute(tone);Check(a.frames==17 && a.data.size()==17*560,"LFR shape incorrect");Check(a.data==b.data,"Frontend nondeterministic");for(float v:a.data)Check(std::isfinite(v),"Nonfinite feature");
 bool rejected=false;try{EndpointConfig bad;bad.max_segment_ms=0;Endpoint e(bad,[](Segment){});}catch(const std::exception&){rejected=true;}Check(rejected,"Invalid endpoint accepted");
 // Stable prefixes must be byte-identical to the eventual offline features.
 for(bool snip:{true,false}){
  FrontendConfig fc;fc.snip_edges=snip;Frontend stable(fc);auto full=stable.Compute(tone);
  for(size_t n:{size_t(0),size_t(159),size_t(399),size_t(880),size_t(3760),size_t(16000)}){
   std::vector<int16_t> prefix(tone.begin(),tone.begin()+n);auto partial=stable.Compute(prefix,false);
   Check(partial.frames==stable.StableFrames(n),"Stable frame estimate mismatch");
   Check(partial.frames<=full.frames,"Stable frame count exceeds final");
   Check(std::equal(partial.data.begin(),partial.data.end(),full.data.begin()),"Partial feature prefix changed with right context");
  }
 }
 // Progress is tied to analysis frames, not caller chunks. Final closes its
 // segment before any subsequent snapshot and Finish is idempotent.
 using Snapshot=std::pair<uint64_t,size_t>;
 auto progress=[&](const std::vector<int16_t>& pcm,size_t chunk,EndpointConfig config){
  std::vector<Snapshot> snapshots;size_t finals=0;Endpoint e(config,[&](Segment){++finals;},[&](uint64_t start,const std::vector<int16_t>& active){snapshots.emplace_back(start,active.size());});
  for(size_t i=0;i<pcm.size();i+=chunk)e.Accept(pcm.data()+i,std::min(chunk,pcm.size()-i));
  e.Finish();auto count=finals;e.Finish();Check(finals==count,"EOS emitted twice");return snapshots;
 };
 auto snapshots=progress(p,1,{});Check(!snapshots.empty(),"No active progress");
 for(size_t chunk:{320,1600,5120})Check(progress(p,chunk,{})==snapshots,"Chunk-dependent progress");
 Check(progress(std::vector<int16_t>(32000),320,{}).empty(),"Silence progress emitted");
 Check(progress(std::vector<int16_t>(800,1200),320,{}).empty(),"Below-min-speech progress emitted");
 auto capped=progress(tone,1,cap);for(size_t chunk:{320,1600,5120})Check(progress(tone,chunk,cap)==capped,"Cap progress chunk dependent");
 std::cout<<"frontend/endpoint tests passed\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
