#include "sensevoice/frontend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
namespace sensevoice {
Endpoint::Endpoint(EndpointConfig c,Emit emit,Progress progress):config_(c),emit_(std::move(emit)),progress_(std::move(progress)) {
  if(c.sample_rate!=16000 || c.frame_ms<1 || c.frame_ms>100 || c.silence_ms<1 ||
     c.silence_ms>10000 || c.preroll_ms<0 || c.preroll_ms>2000 ||
     c.min_speech_ms<0 || c.min_speech_ms>c.max_segment_ms || c.max_segment_ms<100 ||
     c.max_segment_ms>30000 || c.preroll_ms>=c.max_segment_ms ||
     !std::isfinite(c.rms_threshold) || c.rms_threshold<0 || !emit_)
    throw std::runtime_error("Invalid endpoint configuration");
  frame_samples_=c.sample_rate*c.frame_ms/1000;
  max_samples_=c.sample_rate*c.max_segment_ms/1000;
  preroll_samples_=c.sample_rate*c.preroll_ms/1000;
  frame_.reserve(frame_samples_); active_.reserve(max_samples_);
}
void Endpoint::Accept(const int16_t* p,size_t n) {
  if(finished_) throw std::runtime_error("Endpoint already finished");
  while(n) {size_t k=std::min(n,frame_samples_-frame_.size()); frame_.insert(frame_.end(),p,p+k);p+=k;n-=k;if(frame_.size()==frame_samples_) Frame();}
}
void Endpoint::FlushSegment() {
  if(!active_.empty() && voiced_samples_>=size_t(config_.sample_rate*config_.min_speech_ms/1000)) {
    Segment s; s.start_sample=start_; s.samples.swap(active_); emit_(std::move(s));
  }
  active_.clear();voiced_samples_=silence_samples_=0;
}
void Endpoint::Frame() {
  double sum=0;for(auto s:frame_) sum+=double(s)*s;
  bool voiced=std::sqrt(sum/std::max(size_t(1),frame_.size()))>=config_.rms_threshold;
  if(active_.empty()) {
    if(voiced) {start_=position_-preroll_.size();active_.swap(preroll_);preroll_.clear();}
    else {
      preroll_.insert(preroll_.end(),frame_.begin(),frame_.end());
      if(preroll_.size()>preroll_samples_) preroll_.erase(preroll_.begin(),preroll_.end()-preroll_samples_);
      position_+=frame_.size();frame_.clear();return;
    }
  }
  // Split exactly at the cap, even when it is not a multiple of analysis frames.
  size_t offset=0;
  while(offset<frame_.size()) {
    size_t take=std::min(frame_.size()-offset,max_samples_-active_.size());
    active_.insert(active_.end(),frame_.begin()+offset,frame_.begin()+offset+take);
    if(voiced) {voiced_samples_+=take;silence_samples_=0;} else silence_samples_+=take;
    offset+=take;
    if(active_.size()==max_samples_) {FlushSegment();start_=position_+offset;}
  }
  position_+=frame_.size();frame_.clear();
  if(silence_samples_>=size_t(config_.sample_rate*config_.silence_ms/1000)) FlushSegment();
  else if(progress_ && !active_.empty() &&
          voiced_samples_>=size_t(config_.sample_rate*config_.min_speech_ms/1000))
    progress_(start_,active_);
}
void Endpoint::Reset() {
  frame_.clear(); preroll_.clear(); active_.clear();
  position_=start_=0; voiced_samples_=silence_samples_=0; finished_=false;
}
void Endpoint::Finish(){if(finished_)return; if(!frame_.empty())Frame();FlushSegment();preroll_.clear();finished_=true;}
namespace {
uint16_t U16(const unsigned char* p){return uint16_t(p[0])|(uint16_t(p[1])<<8);}
uint32_t U32(const unsigned char* p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
void Exact(std::istream& in,unsigned char* p,size_t n){if(!in.read(reinterpret_cast<char*>(p),n))throw std::runtime_error("Truncated WAV/PCM stream");}
void Pcm(std::istream& in,uint64_t bytes,bool bounded,size_t chunk,const std::function<void(const int16_t*,size_t)>& emit) {
  if(!chunk || chunk>16000*30) throw std::runtime_error("Invalid input chunk size");
  std::vector<unsigned char> raw(chunk*2);std::vector<int16_t> pcm(chunk);
  while(!bounded || bytes) {
    size_t want=bounded?std::min<uint64_t>(bytes,raw.size()):raw.size();
    in.read(reinterpret_cast<char*>(raw.data()),want);size_t n=in.gcount();
    if(bounded && n!=want) throw std::runtime_error("Truncated WAV data");
    if(n%2) throw std::runtime_error("Odd PCM16 byte count");
    for(size_t i=0;i<n/2;++i) pcm[i]=static_cast<int16_t>(U16(raw.data()+2*i));
    if(n)emit(pcm.data(),n/2);
    if(bounded)bytes-=n;
    if(!bounded && n<want){if(in.bad() || (!in.eof() && in.fail()))throw std::runtime_error("PCM stdin read failure");break;}
  }
}
}
void ReadWav(const std::string& path,const std::function<void(const int16_t*,size_t)>& emit,size_t chunk) {
  std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("Cannot open WAV: "+path);
  in.seekg(0,std::ios::end);auto end=in.tellg();in.seekg(0);
  unsigned char h[12];Exact(in,h,12);
  if(std::memcmp(h,"RIFF",4)||std::memcmp(h+8,"WAVE",4))throw std::runtime_error("Expected RIFF/WAVE");
  uint64_t limit=uint64_t(U32(h+4))+8,pos=12;
  if(limit<12 || end<0 || limit>uint64_t(end))throw std::runtime_error("Invalid RIFF size");
  bool fmt=false,data=false;uint64_t data_pos=0,data_bytes=0;
  while(pos+8<=limit) {
    unsigned char c[8];Exact(in,c,8);pos+=8;uint32_t n=U32(c+4);uint64_t padded=uint64_t(n)+(n&1);
    if(padded>limit-pos)throw std::runtime_error("WAV chunk exceeds RIFF");
    if(!std::memcmp(c,"fmt ",4)) {
      if(fmt || n<16 || n>65536)throw std::runtime_error("Invalid WAV fmt chunk");
      std::vector<unsigned char> b(n);Exact(in,b.data(),n);
      if(U16(b.data())!=1 || U16(b.data()+2)!=1 || U32(b.data()+4)!=16000 ||
         U32(b.data()+8)!=32000 || U16(b.data()+12)!=2 || U16(b.data()+14)!=16)
        throw std::runtime_error("WAV must be PCM16 mono 16000 Hz");
      fmt=true;if(n&1)in.seekg(1,std::ios::cur);
    } else {
      if(!std::memcmp(c,"data",4)) {if(data || n%2)throw std::runtime_error("Invalid WAV data chunk");data=true;data_pos=pos;data_bytes=n;}
      in.seekg(padded,std::ios::cur);
    }
    if(!in)throw std::runtime_error("WAV seek failed");
    pos+=padded;
  }
  if(pos!=limit || !fmt || !data)throw std::runtime_error("Missing or malformed WAV chunks");
  in.seekg(data_pos);Pcm(in,data_bytes,true,chunk,emit);
}
void ReadPcmStdin(const std::function<void(const int16_t*,size_t)>& emit,size_t chunk){Pcm(std::cin,0,false,chunk,emit);}
}
