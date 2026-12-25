#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
namespace sensevoice {
struct FrontendConfig {
  int sample_rate=16000, num_mel_bins=80, lfr_m=7, lfr_n=6, blank_id=0;
  float frame_length_ms=25, frame_shift_ms=10, dither=0, energy_floor=0;
  bool snip_edges=true;
  std::string window_type="hamming", cmvn_file, bpe_model, vocab_file;
  static FrontendConfig Load(const std::string& path);
};
struct Features { std::vector<float> data; int frames=0, bins=560; };
class Frontend {
 public:
  explicit Frontend(FrontendConfig config);
  // Nonfinal features never replicate an incomplete right-context LFR window.
  Features Compute(const std::vector<int16_t>& samples, bool final=true) const;
  int StableFrames(size_t samples) const;
 private:
  FrontendConfig config_;
  std::vector<float> shift_, scale_;
};
struct Segment { uint64_t start_sample=0; std::vector<int16_t> samples; };
struct EndpointConfig {
  int sample_rate=16000, frame_ms=10, silence_ms=600;
  int min_speech_ms=100, preroll_ms=200, max_segment_ms=28000;
  float rms_threshold=200;
};
class Endpoint {
 public:
  using Emit=std::function<void(Segment)>;
  // Synchronous frame-clock snapshot, valid only during the callback. Fired only
  // for min-speech-qualified, still-active segments (never after their final).
  using Progress=std::function<void(uint64_t,const std::vector<int16_t>&)>;
  Endpoint(EndpointConfig config, Emit emit, Progress progress={});
  void Accept(const int16_t* samples, size_t count);
  void Finish();
  // Discard all audio/endpoint clocks; preserve configuration and callbacks.
  void Reset();
 private:
  void Frame();
  void FlushSegment();
  EndpointConfig config_; Emit emit_; Progress progress_;
  size_t frame_samples_, max_samples_, preroll_samples_;
  std::vector<int16_t> frame_, preroll_, active_;
  uint64_t position_=0, start_=0;
  size_t voiced_samples_=0, silence_samples_=0;
  bool finished_=false;
};
void ReadWav(const std::string& path,
             const std::function<void(const int16_t*, size_t)>& accept,
             size_t chunk_samples=16000);
void ReadPcmStdin(const std::function<void(const int16_t*, size_t)>& accept,
                  size_t chunk_samples=1600);
}
