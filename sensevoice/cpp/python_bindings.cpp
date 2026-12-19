#include "sensevoice/runner.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace py = pybind11;
namespace {
// Copy before releasing the GIL: callers may reuse a mutable audio buffer as soon
// as this call returns; native inference never retains Python-owned memory.
std::vector<int16_t> Pcm(py::handle input) {
  if (PyBytes_Check(input.ptr())) {
    const auto size = PyBytes_GET_SIZE(input.ptr());
    if (size % 2) throw py::value_error("PCM16LE bytes must have even length");
    const auto* bytes = reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(input.ptr()));
    std::vector<int16_t> pcm(size / 2);
    for (size_t i = 0; i < pcm.size(); ++i) {
      uint16_t value = uint16_t(bytes[2*i]) | (uint16_t(bytes[2*i+1]) << 8);
      const int signed_value = value < 32768 ? int(value) : int(value) - 65536;
      pcm[i] = static_cast<int16_t>(signed_value);
    }
    return pcm;
  }
  if (!PyObject_CheckBuffer(input.ptr()))
    throw py::type_error("PCM must be bytes or a contiguous signed int16 buffer");
  auto info = py::reinterpret_borrow<py::buffer>(input).request();
  const auto& f = info.format;
  if (info.ndim != 1 || info.itemsize != 2 ||
      (f != "h" && f != "@h" && f != "=h") ||
      (info.size > 1 && info.strides[0] != 2))
    throw py::type_error("PCM buffer must be one-dimensional contiguous native signed int16");
  std::vector<int16_t> pcm(info.size);
  if (!pcm.empty()) std::memcpy(pcm.data(), info.ptr, pcm.size()*sizeof(int16_t));
  return pcm;
}
struct Event {
  uint64_t segment, revision, start_sample, end_sample;
  bool is_final;
  std::string text;
  std::vector<int> token_ids;
  int feature_frames, output_frames;
  double inference_ms;
};
class NativeStream {
 public:
  NativeStream(const std::string& engine, const std::string& frontend,
               const std::vector<std::string>& plugins, bool partial, int interval,
               float threshold, int silence, int min_speech, int preroll, int max_segment) {
    if (interval < 1 || interval > 28000) throw py::value_error("partial_interval_ms must be in [1,28000]");
    if (!std::isfinite(threshold) || threshold < 0) throw py::value_error("rms_threshold must be finite and nonnegative");
    sensevoice::EndpointConfig ec;
    ec.rms_threshold=threshold; ec.silence_ms=silence; ec.min_speech_ms=min_speech;
    ec.preroll_ms=preroll; ec.max_segment_ms=max_segment;
    py::gil_scoped_release release;
    auto config = sensevoice::FrontendConfig::Load(frontend);
    if (partial) {
      sensevoice::StreamingConfig sc; sc.partial=true; sc.partial_interval_ms=interval;
      recognizer_ = std::make_unique<sensevoice::StreamingRecognizer>(engine,config,plugins,ec,sc,
        [this](const sensevoice::RecognitionEvent& e) {
          Collect(e.segment_id,e.revision,e.is_final,e.start_sample,e.end_sample,e.features,e.result);
        });
    } else {
      // Adapt the existing final-only callback, without changing the native protocol.
      recognizer_ = std::make_unique<sensevoice::StreamingRecognizer>(engine,config,plugins,ec,
        [this](const sensevoice::Segment& s,const sensevoice::Features& f,const sensevoice::Result& r) {
          Collect(segment_++,0,true,s.start_sample,s.start_sample+s.samples.size(),f,r);
        });
    }
  }
  std::vector<Event> Accept(py::handle data) {
    auto pcm=Pcm(data);
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check();
    if (finished_) throw std::runtime_error("StreamingASR has finished");
    try { recognizer_->Accept(pcm.data(),pcm.size()); }
    catch (...) { failed_=true; events_.clear(); throw; }
    return Drain();
  }
  std::vector<Event> Finish() {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check();
    if (finished_) return {};
    finished_=true;
    try { recognizer_->Finish(); }
    catch (...) { failed_=true; events_.clear(); throw; }
    return Drain();
  }
  void Close() {
    // Release BEFORE taking the lock: an active call must reacquire the GIL.
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    recognizer_.reset(); events_.clear();
  }
 private:
  void Check() const {
    if (!recognizer_) throw std::runtime_error("StreamingASR is closed");
    if (failed_) throw std::runtime_error("StreamingASR failed; close and create a new stream");
  }
  void Collect(uint64_t segment,uint64_t revision,bool final,uint64_t start,uint64_t end,
               const sensevoice::Features& f,const sensevoice::Result& r) {
    events_.push_back({segment,revision,start,end,final,r.text,r.token_ids,f.frames,r.output_frames,r.inference_ms});
  }
  std::vector<Event> Drain() { std::vector<Event> out; out.swap(events_); return out; }
  std::mutex mutex_;
  std::unique_ptr<sensevoice::StreamingRecognizer> recognizer_;
  std::vector<Event> events_;
  uint64_t segment_=0;
  bool finished_=false, failed_=false;
};
py::list Events(const std::vector<Event>& events) {
  py::list out;
  for (const auto& e: events) {
    py::dict d;
    d["segment"]=e.segment; d["revision"]=e.revision; d["is_final"]=e.is_final;
    d["start_sample"]=e.start_sample; d["end_sample"]=e.end_sample;
    d["start_ms"]=e.start_sample/16.0; d["end_ms"]=e.end_sample/16.0;
    d["text"]=e.text; d["token_ids"]=e.token_ids;
    d["feature_frames"]=e.feature_frames; d["output_frames"]=e.output_frames;
    d["inference_ms"]=e.inference_ms; out.append(d);
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_sensevoice_runtime, m) {
  m.doc()="Synchronous persistent SenseVoice C++ streaming runtime (16kHz mono PCM16)";
  py::class_<NativeStream>(m,"StreamingRecognizer")
    .def(py::init<const std::string&,const std::string&,const std::vector<std::string>&,
                  bool,int,float,int,int,int,int>(),
         py::arg("engine"),py::arg("frontend"),py::arg("plugins"),
         py::arg("partial")=true,py::arg("partial_interval_ms")=240,
         py::arg("rms_threshold")=200,py::arg("silence_ms")=600,
         py::arg("min_speech_ms")=100,py::arg("preroll_ms")=200,py::arg("max_segment_ms")=28000)
    .def("accept_pcm16",[](NativeStream& self,py::handle data){return Events(self.Accept(data));})
    .def("finish",[](NativeStream& self){return Events(self.Finish());})
    .def("close",&NativeStream::Close);
}
