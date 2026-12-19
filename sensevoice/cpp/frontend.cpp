#include "sensevoice/frontend.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include "kaldi-native-fbank/csrc/online-feature.h"
namespace sensevoice {
FrontendConfig FrontendConfig::Load(const std::string& path) {
  std::ifstream f(path); if(!f) throw std::runtime_error("Cannot open frontend: "+path);
  nlohmann::json j; f>>j; FrontendConfig c;
#define FIELD(x) if(j.contains(#x)) j.at(#x).get_to(c.x)
  FIELD(sample_rate); FIELD(num_mel_bins); FIELD(lfr_m); FIELD(lfr_n);
  FIELD(frame_length_ms); FIELD(frame_shift_ms); FIELD(dither); FIELD(energy_floor);
  FIELD(snip_edges); FIELD(window_type); FIELD(cmvn_file); FIELD(bpe_model); FIELD(vocab_file); FIELD(blank_id);
#undef FIELD
  auto resolve=[&](std::string& s){if(!s.empty() && std::filesystem::path(s).is_relative()) s=(std::filesystem::path(path).parent_path()/s).string();};
  resolve(c.cmvn_file); resolve(c.bpe_model); resolve(c.vocab_file);
  if(c.sample_rate!=16000 || c.num_mel_bins!=80 || c.lfr_m!=7 || c.lfr_n!=6 ||
     !std::isfinite(c.frame_length_ms) || c.frame_length_ms<=0 || c.frame_length_ms>100 ||
     !std::isfinite(c.frame_shift_ms) || c.frame_shift_ms<=0 || c.frame_shift_ms>100 ||
     !std::isfinite(c.dither) || c.dither<0 || !std::isfinite(c.energy_floor) || c.energy_floor<0)
    throw std::runtime_error("Invalid frontend configuration; expected 16kHz, 80 mel bins, LFR7/6");
  return c;
}
Frontend::Frontend(FrontendConfig config):config_(std::move(config)) {
  if(config_.cmvn_file.empty()) return;
  std::ifstream in(config_.cmvn_file); if(!in) throw std::runtime_error("Cannot open CMVN");
  std::string line; std::vector<float>* target=nullptr;
  while(std::getline(in,line)) {
    if(line.find("<AddShift>")!=std::string::npos) target=&shift_;
    else if(line.find("<Rescale>")!=std::string::npos) target=&scale_;
    else if(target && line.find('[')!=std::string::npos) {
      auto a=line.find('['), b=line.find(']',a);
      if(b==std::string::npos) throw std::runtime_error("CMVN vector must end with ]");
      std::istringstream values(line.substr(a+1,b-a-1)); float x;
      while(values>>x) {if(!std::isfinite(x)) throw std::runtime_error("Nonfinite CMVN"); target->push_back(x);}
      if(!values.eof()) throw std::runtime_error("Invalid CMVN numeric vector");
      target=nullptr;
    }
  }
  if(shift_.size()!=560 || scale_.size()!=560) throw std::runtime_error("CMVN requires 560 shifts and scales");
}
int Frontend::StableFrames(size_t samples) const {
  knf::FrameExtractionOptions o;
  o.samp_freq=config_.sample_rate;o.frame_length_ms=config_.frame_length_ms;
  o.frame_shift_ms=config_.frame_shift_ms;o.snip_edges=config_.snip_edges;
  int n=knf::NumFrames(samples,o,false),right=(config_.lfr_m-1)/2;
  return n>right?(n-1-right)/config_.lfr_n+1:0;
}
Features Frontend::Compute(const std::vector<int16_t>& samples,bool final) const {
  if(samples.size()>16000*31) throw std::runtime_error("Frontend segment exceeds 31-second bound");
  knf::FbankOptions o;
  o.frame_opts.samp_freq=config_.sample_rate; o.frame_opts.frame_length_ms=config_.frame_length_ms;
  o.frame_opts.frame_shift_ms=config_.frame_shift_ms; o.frame_opts.dither=config_.dither;
  o.frame_opts.snip_edges=config_.snip_edges; o.frame_opts.window_type=config_.window_type;
  o.mel_opts.num_bins=config_.num_mel_bins; o.energy_floor=config_.energy_floor;
  knf::OnlineFbank f(o); std::vector<float> waveform(samples.begin(),samples.end());
  if(!waveform.empty()) f.AcceptWaveform(config_.sample_rate,waveform.data(),waveform.size());
  if(final) f.InputFinished();
  Features out; int n=f.NumFramesReady(); if(!n) return out;
  // LFR t spans [6t-3,6t+3]. Left padding is stable; right padding is
  // permitted only on final. Do not finish fbank on partials either (snip_edges=false).
  int right=(config_.lfr_m-1)/2;
  out.frames=final?(n+config_.lfr_n-1)/config_.lfr_n:
    (n>right?(n-1-right)/config_.lfr_n+1:0);
  out.data.reserve(out.frames*560);
  for(int t=0;t<out.frames;++t) for(int m=0;m<config_.lfr_m;++m) {
    int frame=std::clamp(t*config_.lfr_n+m-(config_.lfr_m-1)/2,0,n-1);
    const float* p=f.GetFrame(frame);
    for(int b=0;b<80;++b) {
      int d=m*80+b; float v=p[b];
      if(!shift_.empty()) v=(v+shift_[d])*scale_[d];
      if(!std::isfinite(v)) throw std::runtime_error("Nonfinite frontend feature");
      out.data.push_back(v);
    }
  }
  return out;
}
}
