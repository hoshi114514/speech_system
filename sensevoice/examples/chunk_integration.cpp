// Example integration contract (build after native runtime library is available).
// Upstream owns PCM blocks and any denoiser/resampler. No microphone access.
#include "sensevoice/runner.h"
#include <cstdint>
#include <iostream>
#include <vector>

// Illustrative function: upstream calls feed() for each denoised PCM16 chunk.
void RecognizeChunks(const std::vector<std::vector<int16_t>>& chunks,
                     const std::string& engine_path,
                     const std::string& plugin_path,
                     const std::string& frontend_path) {
  auto frontend = sensevoice::FrontendConfig::Load(frontend_path);
  sensevoice::EndpointConfig endpoint;
  endpoint.max_segment_ms = 28000;
  sensevoice::StreamingRecognizer recognizer(
      engine_path, frontend, {plugin_path}, endpoint,
      [](const sensevoice::Segment&, const sensevoice::Features&,
         const sensevoice::Result& result) {
        std::cout << result.text << '\n';
      });
  for (const auto& pcm : chunks) {
    // sample count, NOT pcm.size()*sizeof(int16_t)
    recognizer.Accept(pcm.data(), pcm.size());
  }
  recognizer.Finish();  // required to emit a remaining EOS tail
}
