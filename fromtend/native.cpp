#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <onnxruntime_cxx_api.h>
#include <kaldi-native-fbank/csrc/online-feature.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
using Audio = py::array_t<float, py::array::c_style | py::array::forcecast>;
struct Runtime {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "frontend"};
  Ort::SessionOptions options;
  Ort::Session session{nullptr};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Runtime(const std::string& path, int threads) {
    if (threads < 1) throw std::invalid_argument("threads must be positive");
    options.SetIntraOpNumThreads(threads); options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session = Ort::Session(env, path.c_str(), options);
  }
  Ort::Value tensor(float* p, size_t n, const std::vector<int64_t>& shape) {
    return Ort::Value::CreateTensor<float>(memory,p,n,shape.data(),shape.size());
  }
};
struct Silero : Runtime {
  std::array<float,256> state{};
  std::array<float,64> context{};
  Silero(const std::string& path,int threads):Runtime(path,threads){}
  void reset(){state.fill(0);context.fill(0);}
  float process(Audio audio) {
    if(audio.ndim()!=1 || audio.size()!=512) throw std::invalid_argument("Expected 512 mono float32 samples at 16 kHz");
    std::array<float,576> input;
    std::copy(context.begin(),context.end(),input.begin());
    std::copy(audio.data(),audio.data()+512,input.begin()+64);
    py::gil_scoped_release release;
    int64_t sr=16000;
    std::vector<Ort::Value> values;
    values.push_back(tensor(input.data(),input.size(),{1,576}));
    values.push_back(tensor(state.data(),state.size(),{2,1,128}));
    values.push_back(Ort::Value::CreateTensor<int64_t>(memory,&sr,1,nullptr,0));
    const char* names[]={"input","state","sr"}; const char* outputs[]={"output","stateN"};
    auto result=session.Run(Ort::RunOptions{nullptr},names,values.data(),3,outputs,2);
    if(result[1].GetTensorTypeAndShapeInfo().GetElementCount()!=256) throw std::runtime_error("Unexpected Silero state");
    float probability=result[0].GetTensorData<float>()[0];
    std::copy_n(result[1].GetTensorData<float>(),256,state.begin());
    std::copy(input.end()-64,input.end(),context.begin());
    return probability;
  }
};
struct TurnSense : Runtime {
  std::vector<float> means,scales;
  knf::FbankOptions fbank_options;
  TurnSense(const std::string& model,const std::string& cmvn,int threads):Runtime(model,threads){
    fbank_options.frame_opts.samp_freq=16000;
    fbank_options.frame_opts.dither=0;
    fbank_options.frame_opts.window_type="hamming";
    fbank_options.frame_opts.frame_length_ms=25;
    fbank_options.frame_opts.frame_shift_ms=10;
    fbank_options.frame_opts.snip_edges=true;
    fbank_options.mel_opts.num_bins=80;
    fbank_options.energy_floor=0;
    std::ifstream in(cmvn); if(!in) throw std::runtime_error("Cannot open CMVN: "+cmvn);
    std::string line; int mode=0;
    while(std::getline(in,line)){
      if(line.find("<AddShift>")!=std::string::npos){mode=1;continue;}
      if(line.find("<Rescale>")!=std::string::npos){mode=2;continue;}
      if(mode && line.find("<LearnRateCoef>")!=std::string::npos){
        auto a=line.find('['),b=line.find(']');
        if(a==std::string::npos||b==std::string::npos) throw std::runtime_error("Unsupported CMVN format");
        std::istringstream ss(line.substr(a+1,b-a-1));float x;
        auto& dst=mode==1?means:scales; while(ss>>x)dst.push_back(x);mode=0;
      }
    }
    if(means.size()!=560||scales.size()!=560)throw std::runtime_error("Expected 560-dimensional CMVN");
  }
  std::vector<float> predict(Audio audio){
    if(audio.ndim()!=1||audio.size()<400)throw std::invalid_argument("Expected >=25 ms mono PCM, 16 kHz");
    size_t count=std::min<size_t>(audio.size(),128000);
    std::vector<float> wave(audio.data()+audio.size()-count,audio.data()+audio.size());
    py::gil_scoped_release release;
    for(auto& x:wave){if(!std::isfinite(x))throw std::invalid_argument("Nonfinite PCM");x*=32768.f;}
    knf::OnlineFbank fb(fbank_options);fb.AcceptWaveform(16000,wave.data(),wave.size());
    int n=fb.NumFramesReady();if(n<1)throw std::runtime_error("No feature frames");
    int64_t length=(n+5)/6;
    std::vector<float> features(length*560);
    for(int t=0;t<length;++t)for(int j=0;j<7;++j){
      const float* frame=fb.GetFrame(std::clamp(t*6+j-3,0,n-1));
      for(int k=0;k<80;++k){int d=j*80+k;features[t*560+d]=(frame[k]+means[d])*scales[d];}
    }
    std::vector<Ort::Value> inputs;
    inputs.push_back(tensor(features.data(),features.size(),{1,length,560}));
    int64_t one=1;
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory,&length,1,&one,1));
    const char* names[]={"feats","feat_lengths"};const char* outputs[]={"logits"};
    auto result=session.Run(Ort::RunOptions{nullptr},names,inputs.data(),2,outputs,1);
    if(result[0].GetTensorTypeAndShapeInfo().GetElementCount()!=3)throw std::runtime_error("Expected 3 classes");
    auto data=result[0].GetTensorData<float>();std::vector<float> probs(data,data+3);
    float sum=0;bool probability=true;
    for(auto v:probs){if(!std::isfinite(v))throw std::runtime_error("Nonfinite logits");sum+=v;probability&=v>=0&&v<=1;}
    if(!(probability&&std::abs(sum-1.f)<=0.00011f)){
      float max=*std::max_element(probs.begin(),probs.end());sum=0;
      for(auto& v:probs){v=std::exp(v-max);sum+=v;}for(auto& v:probs)v/=sum;
    }
    return probs;
  }
};
PYBIND11_MODULE(_frontend,m){
  m.doc()="Native CPU Silero and TurnSense; one instance per worker/audio stream (not thread-safe).";
  py::class_<Silero>(m,"Silero").def(py::init<const std::string&,int>(),py::arg("model"),py::arg("threads")=1).def("process",&Silero::process).def("reset",&Silero::reset);
  py::class_<TurnSense>(m,"TurnSense").def(py::init<const std::string&,const std::string&,int>(),py::arg("model"),py::arg("cmvn"),py::arg("threads")=1).def("predict",&TurnSense::predict);
}
