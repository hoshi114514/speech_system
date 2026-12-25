#pragma once
#include "sensevoice/frontend.h"
#include <memory>
#include <map>
#include <string>
#include <vector>
namespace sensevoice {
struct Result {std::string text;std::vector<int> token_ids;int output_frames=0;double inference_ms=0;};
class Runner {
 public:
 Runner(const std::string& engine,const FrontendConfig& frontend,const std::vector<std::string>& plugins);
 ~Runner();
 Result Infer(const Features& features,int language,int textnorm);
 int max_frames() const;
 uint64_t inference_count() const;
 private: struct Impl;std::unique_ptr<Impl> impl_;
};
struct StreamingConfig { bool partial=false; int partial_interval_ms=240; bool event_driven=false; };
// Every event replaces the complete hypothesis for segment_id, never an append.
// Raw token ids retain the four query positions for offline compatibility;
// display text filters their control tags just as the final-only decoder does.
struct RecognitionEvent {
 uint64_t segment_id=0,revision=0,start_sample=0,end_sample=0;
 bool is_final=false;
 Features features; Result result;
};
// Embedded upstream audio entry point: signed PCM16 samples, 16kHz mono.
// Calls and callbacks are synchronous, single-threaded. Legacy Emit is final-only;
// EventEmit reports complete revisable partials and one final per ASR segment,
// not an upstream conversational-turn decision. Finish flushes EOS only once.
class StreamingRecognizer {
 public:
 using Emit=std::function<void(const Segment&,const Features&,const Result&)>;
 using EventEmit=std::function<void(const RecognitionEvent&)>;
 StreamingRecognizer(const std::string& engine,const FrontendConfig& frontend,
                     const std::vector<std::string>& plugins,EndpointConfig endpoint,Emit emit);
 StreamingRecognizer(const std::string& engine,const FrontendConfig& frontend,
                     const std::vector<std::string>& plugins,EndpointConfig endpoint,
                     StreamingConfig streaming,EventEmit emit);
 void Accept(const int16_t* pcm,size_t count);
 void Finish();
 // Event-driven only: full-prefix final-style frontend, without ending input.
 // sample_end is exclusive; UINT64_MAX selects all currently buffered samples.
 // Identical prefixes reuse their result even after more PCM has arrived.
 RecognitionEvent Snapshot(uint64_t sample_end=UINT64_MAX);
 uint64_t inference_count() const { return runner_.inference_count(); }
 // Reset stream-local PCM, endpoint and hypothesis state, never Runner/engine.
 // Frontend and CTC decoding are stateless per inference in this implementation.
 void Reset();
 private:
 void Final(Segment segment);
 void Partial(uint64_t start,const std::vector<int16_t>& samples);
 void Event(uint64_t start,size_t samples,Features features,bool final);
 Frontend frontend_;Runner runner_;Emit emit_;EventEmit event_emit_;
 StreamingConfig streaming_;int interval_frames_=4,last_partial_frames_=0;
 uint64_t segment_id_=0,revision_=0;
 Endpoint endpoint_;
 std::vector<int16_t> pcm_;
 // Cache only decoded results/shape metadata, not large feature matrices.
 std::map<uint64_t,RecognitionEvent> snapshots_;
 bool finished_=false;
};
}
