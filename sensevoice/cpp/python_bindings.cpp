#include "sensevoice/runner.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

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
  std::string task_id;
  bool snapshot=false;
  std::string snapshot_id;
};
class NativeStream {
 public:
  NativeStream(const std::string& engine, const std::string& frontend,
               const std::vector<std::string>& plugins, bool partial, int interval,
               float threshold, int silence, int min_speech, int preroll, int max_segment,
               bool event_driven):event_driven_(event_driven) {
    if (interval < 1 || interval > 28000) throw py::value_error("partial_interval_ms must be in [1,28000]");
    if (!std::isfinite(threshold) || threshold < 0) throw py::value_error("rms_threshold must be finite and nonnegative");
    sensevoice::EndpointConfig ec;
    ec.rms_threshold=threshold; ec.silence_ms=silence; ec.min_speech_ms=min_speech;
    ec.preroll_ms=preroll; ec.max_segment_ms=max_segment;
    py::gil_scoped_release release;
    auto config = sensevoice::FrontendConfig::Load(frontend);
    if (partial || event_driven_) {
      sensevoice::StreamingConfig sc; sc.partial=partial; sc.partial_interval_ms=interval;
      sc.event_driven=event_driven_;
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
  void StartTask(const std::string& id) {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check();
    if (id.empty()) throw std::invalid_argument("task_id must be nonempty");
    // Retry of an active start is harmless, not an implicit audio discard.
    if (task_mode_ && task_active_ && task_id_==id) return;
    if (used_tasks_.count(id)) throw std::runtime_error("task_id cannot be reused");
    ResetState();
    task_mode_=task_active_=true; task_id_=id; used_tasks_.insert(id);
  }
  void Reset(const std::string& id) {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check();
    if (task_mode_ && id!=task_id_) throw std::runtime_error("stale or missing task_id");
    if (!task_mode_ && !id.empty()) throw std::runtime_error("call start_task first");
    ResetState();
    if (task_mode_) task_active_=false;
  }
  std::vector<Event> Accept(py::handle data,const std::string& id) {
    auto pcm=Pcm(data);
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check(); CheckTask(id);
    if (finished_) throw std::runtime_error("StreamingASR has finished");
    // A task is bounded as a whole; legacy streams retain endpoint splitting.
    if ((task_mode_ || event_driven_) && pcm.size()>448000-task_samples_)
      throw std::runtime_error("task exceeds 28 seconds; finish or cancel it");
    task_samples_+=pcm.size();
    try { recognizer_->Accept(pcm.data(),pcm.size()); }
    catch (...) { failed_=true; events_.clear(); throw; }
    return Drain();
  }
  std::vector<Event> Snapshot(const std::string& id,uint64_t end,const std::string& snapshot_id) {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check(); CheckTask(id);
    if (!event_driven_) throw std::runtime_error("recognize_snapshot requires event_driven=True");
    if (finished_) throw std::runtime_error("StreamingASR has finished");
    if (end==UINT64_MAX) end=task_samples_;
    if (end>task_samples_) throw std::invalid_argument("sample_end exceeds received PCM");
    auto found=snapshot_ids_.find(snapshot_id);
    if (!snapshot_id.empty() && found!=snapshot_ids_.end() && found->second!=end)
      throw std::invalid_argument("snapshot_id already refers to a different sample_end");
    sensevoice::RecognitionEvent e;
    try { e=recognizer_->Snapshot(end); }
    catch (...) { failed_=true; events_.clear(); throw; }
    if (!snapshot_id.empty()) snapshot_ids_[snapshot_id]=end;
    if (!end) return {};
    Collect(e.segment_id,e.revision,false,0,end,e.features,e.result);
    events_.back().snapshot=true;events_.back().snapshot_id=snapshot_id;
    return Drain();
  }
  uint64_t InferenceCount() {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check();return recognizer_->inference_count();
  }
  std::vector<Event> Finish(const std::string& id) {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    Check();
    if (task_mode_ && id!=task_id_) throw std::runtime_error("stale or missing task_id");
    if (!task_mode_ && !id.empty()) throw std::runtime_error("call start_task first");
    if (finished_ || (task_mode_ && !task_active_)) return {};
    finished_=true;
    try { recognizer_->Finish(); }
    catch (...) { failed_=true; events_.clear(); throw; }
    task_active_=false;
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
  void ResetState() {
    recognizer_->Reset(); events_.clear(); snapshot_ids_.clear(); segment_=task_samples_=0; finished_=false;
  }
  void CheckTask(const std::string& id) const {
    if (task_mode_) {
      if (!task_active_ || id!=task_id_) throw std::runtime_error("inactive, stale or missing task_id");
    } else if (!id.empty()) throw std::runtime_error("call start_task before task input");
  }
  void Collect(uint64_t segment,uint64_t revision,bool final,uint64_t start,uint64_t end,
               const sensevoice::Features& f,const sensevoice::Result& r) {
    events_.push_back({segment,revision,start,end,final,r.text,r.token_ids,f.frames,r.output_frames,r.inference_ms,task_mode_?task_id_:""});
  }
  std::vector<Event> Drain() { std::vector<Event> out; out.swap(events_); return out; }
  std::mutex mutex_;
  std::unique_ptr<sensevoice::StreamingRecognizer> recognizer_;
  std::vector<Event> events_;
  uint64_t segment_=0, task_samples_=0;
  std::string task_id_;
  std::unordered_set<std::string> used_tasks_;
  std::map<std::string,uint64_t> snapshot_ids_;
  bool event_driven_=false;
  bool task_mode_=false, task_active_=false;
  bool finished_=false, failed_=false;
};
py::list Events(const std::vector<Event>& events) {
  py::list out;
  for (const auto& e: events) {
    py::dict d;
    if (!e.task_id.empty()) d["task_id"]=e.task_id;
    d["segment"]=e.segment; d["revision"]=e.revision; d["is_final"]=e.is_final;
    d["start_sample"]=e.start_sample; d["end_sample"]=e.end_sample;
    d["start_ms"]=e.start_sample/16.0; d["end_ms"]=e.end_sample/16.0;
    if (e.snapshot) {
      d["snapshot_id"]=e.snapshot_id;
      d["sample_end"]=e.end_sample;
      d["processed_through_sample"]=e.end_sample;
    }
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
                  bool,int,float,int,int,int,int,bool>(),
         py::arg("engine"),py::arg("frontend"),py::arg("plugins"),
         py::arg("partial")=true,py::arg("partial_interval_ms")=240,
         py::arg("rms_threshold")=200,py::arg("silence_ms")=600,
         py::arg("min_speech_ms")=100,py::arg("preroll_ms")=200,py::arg("max_segment_ms")=28000,
         py::arg("event_driven")=false)
    .def_property_readonly("inference_count",&NativeStream::InferenceCount)
    .def("recognize_snapshot",[](NativeStream& self,const std::string& id,uint64_t end,const std::string& snapshot_id){
      return Events(self.Snapshot(id,end,snapshot_id));
    },py::arg("task_id")="",py::arg("sample_end")=UINT64_MAX,py::arg("snapshot_id")="")
    .def("start_task",&NativeStream::StartTask,py::arg("task_id"))
    .def("reset",&NativeStream::Reset,py::arg("task_id")="")
    .def("accept_pcm16",[](NativeStream& self,py::handle data,const std::string& id){return Events(self.Accept(data,id));},
         py::arg("pcm"),py::arg("task_id")="")
    .def("finish",[](NativeStream& self,const std::string& id){return Events(self.Finish(id));},py::arg("task_id")="")
    .def("close",&NativeStream::Close);
}
