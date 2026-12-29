/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/trtUtils.h"
#include "profiling/metrics.h"
#include "runtime/imageUtils.h"
#include "runtime/llmInferenceRuntime.h"
#include "runtime/llmRuntimeUtils.h"

#include <chrono>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

using namespace trt_edgellm;
using namespace trt_edgellm::rt;

namespace
{

//! RAII wrapper for CUDA stream management.
class CudaStreamWrapper
{
public:
    CudaStreamWrapper()
    {
        CUDA_CHECK(cudaStreamCreate(&mStream));
    }

    ~CudaStreamWrapper()
    {
        if (mStream != nullptr)
        {
            cudaStreamDestroy(mStream);
        }
    }

    CudaStreamWrapper(CudaStreamWrapper const&) = delete;
    CudaStreamWrapper& operator=(CudaStreamWrapper const&) = delete;

    CudaStreamWrapper(CudaStreamWrapper&& other) noexcept
        : mStream(other.mStream)
    {
        other.mStream = nullptr;
    }

    CudaStreamWrapper& operator=(CudaStreamWrapper&& other) noexcept
    {
        if (this != &other)
        {
            if (mStream != nullptr)
            {
                cudaStreamDestroy(mStream);
            }
            mStream = other.mStream;
            other.mStream = nullptr;
        }
        return *this;
    }

    cudaStream_t get() const
    {
        return mStream;
    }

private:
    cudaStream_t mStream{nullptr};
};

//! Unified Python wrapper for LLMInferenceRuntime.
//! Supports both vanilla decoding (no draft model) and Eagle speculative decoding
//! through constructor overloading — mirrors the C++ unified runtime.
class PyLLMRuntime
{
public:
    //! Vanilla constructor (no speculative decoding).
    PyLLMRuntime(std::string const& engineDir, std::string const& multimodalEngineDir,
        std::unordered_map<std::string, std::string> const& loraWeightsMap)
    {
        mPluginHandle = loadEdgellmPluginLib();
        mRuntime = std::make_unique<LLMInferenceRuntime>(engineDir, multimodalEngineDir, loraWeightsMap, mStream.get());
    }

    //! Eagle speculative decoding constructor.
    PyLLMRuntime(std::string const& engineDir, std::string const& multimodalEngineDir,
        std::unordered_map<std::string, std::string> const& loraWeightsMap, int32_t draftTopK, int32_t draftStep,
        int32_t verifyTreeSize)
    {
        mPluginHandle = loadEdgellmPluginLib();
        SpecDecodeDraftingConfig draftingConfig{draftTopK, draftStep, verifyTreeSize};
        mRuntime = std::make_unique<LLMInferenceRuntime>(
            engineDir, multimodalEngineDir, loraWeightsMap, draftingConfig, mStream.get());
    }

    LLMGenerationResponse handleRequest(LLMGenerationRequest const& request)
    {
        LLMGenerationResponse response;
        try
        {
            bool const success = mRuntime->handleRequest(request, response, mStream.get());
            ELLM_CHECK(success, "Failed to handle generation request");
        }
        catch (...)
        {
            mRuntime->invalidateActiveCache();
            throw;
        }
        return response;
    }

    LLMInferenceRuntime::ChoiceScores scoreChoices(LLMGenerationRequest const& request,
        std::vector<std::string> const& choices, bool diagnosticFullLogits)
    {
        try { return mRuntime->scoreChoices(request,choices,diagnosticFullLogits,mStream.get()); }
        catch (...) { mRuntime->invalidateActiveCache(); throw; }
    }

    LLMInferenceRuntime::ChoiceScores scoreChoicesBranch(LLMGenerationRequest const& request,
        LLMGenerationRequest const& base, std::vector<std::string> const& choices, bool diagnosticFullLogits)
    {
        try { return mRuntime->scoreChoices(request,choices,diagnosticFullLogits,mStream.get(),&base); }
        catch (...) { mRuntime->invalidateActiveCache(); throw; }
    }

    LLMInferenceRuntime::DraftVerificationResult verifyDraft(LLMGenerationRequest const& request,
        std::vector<int32_t> const& ids, int32_t acceptTopK, std::vector<int32_t> const& forcedPrefix,
        bool diagnosticSequential, bool streamOutput)
    {
        try { return mRuntime->verifyDraft(request, ids, acceptTopK, mStream.get(), forcedPrefix, diagnosticSequential, streamOutput); }
        catch (...) { mRuntime->invalidateActiveCache(); throw; }
    }

    LLMInferenceRuntime::DraftVerificationResult verifyDraftOnly(LLMGenerationRequest const& request,
        std::vector<int32_t> const& ids, int32_t acceptTopK)
    {
        try { return mRuntime->verifyDraftOnly(request, ids, acceptTopK, mStream.get()); }
        catch (...) { mRuntime->invalidateActiveCache(); throw; }
    }

    LLMInferenceRuntime::DraftVerificationResult prepareCandidate(LLMGenerationRequest const& request,
        std::vector<int32_t> const& ids, int32_t topK)
    {
        try { return mRuntime->prepareCandidate(request,ids,topK,mStream.get()); }
        catch (...) { mRuntime->invalidateActiveCache(); throw; }
    }
    LLMInferenceRuntime::PreparedTokenOutput outputPreparedTokens(
        LLMInferenceRuntime::DraftVerificationResult& state, int32_t count)
    {
        return mRuntime->outputPreparedTokens(state, count);
    }
    LLMInferenceRuntime::DraftVerificationResult resumePrepared(LLMInferenceRuntime::DraftVerificationResult const& state,
        int32_t budget,std::shared_ptr<StreamChannel> const& channel, float temperature, float topP, int64_t topK,
        bool streamOutput, bool pauseAtBudget)
    {
        try { return mRuntime->resumePrepared(state,budget,channel,mStream.get(),temperature,topP,topK,streamOutput,pauseAtBudget); }
        catch (...) { mRuntime->invalidateActiveCache(); throw; }
    }
    uint64_t activeLease() const { return mRuntime->activeLease(); }
    void discardPrepared() { mRuntime->discardPrepared(); }

    bool captureDecodingCudaGraph()
    {
        return mRuntime->captureDecodingCUDAGraph(mStream.get());
    }

    bool saveSystemPromptKVCache(std::string const& prompt, std::string const& loraWeightsName)
    {
        return mRuntime->genAndSaveSystemPromptKVCache(prompt, loraWeightsName, mStream.get());
    }

    void enableActiveCache(bool enabled) { mRuntime->enableActiveCache(enabled); }
    void invalidateActiveCache() { mRuntime->invalidateActiveCache(); }
    int64_t countInputTokens(std::vector<Message> const& messages)
    {
        return mRuntime->countInputTokens(messages);
    }

    std::pair<int64_t, int64_t> prewarmSystemMessage(std::string const& persona)
    {
        return mRuntime->prewarmSystemMessage(persona, mStream.get());
    }

    std::pair<int64_t, int64_t> getLastPrefillTokens() const
    {
        return mRuntime->getLastPrefillTokens();
    }

    bool hasDraftModel() const
    {
        return mRuntime->hasDraftModel();
    }

    metrics::LLMPrefillMetrics const& getPrefillMetrics() const
    {
        return mRuntime->getPrefillMetrics();
    }

    metrics::LLMGenerationMetrics const& getGenerationMetrics() const
    {
        return mRuntime->getGenerationMetrics();
    }

    metrics::SpecDecodeGenerationMetrics const& getSpecDecodeGenerationMetrics() const
    {
        return mRuntime->getSpecDecodeGenerationMetrics();
    }

    metrics::MultimodalMetrics getMultimodalMetrics() const
    {
        return mRuntime->getMultimodalMetrics();
    }

private:
    CudaStreamWrapper mStream;
    std::unique_ptr<void, DlDeleter> mPluginHandle;
    // Destroy the runtime before unloading the plugins its engines depend on.
    std::unique_ptr<LLMInferenceRuntime> mRuntime;
};

imageUtils::ImageData loadImageFromPath(std::string const& path)
{
    return imageUtils::loadImageFromFile(path);
}

imageUtils::ImageData loadImageFromBytes(py::bytes const& data)
{
    std::string dataStr = data;
    return imageUtils::loadImageFromMemory(reinterpret_cast<unsigned char const*>(dataStr.data()), dataStr.size());
}

} // anonymous namespace

PYBIND11_MODULE(_qwen_runtime, m)
{
    m.doc() = "TensorRT Edge LLM Python Bindings";

    py::class_<LLMInferenceRuntime::ChoiceScores>(m, "ChoiceScores")
        .def_readonly("formatted_prompt", &LLMInferenceRuntime::ChoiceScores::formattedPrompt)
        .def_readonly("prompt_ids", &LLMInferenceRuntime::ChoiceScores::promptIds)
        .def_readonly("choice_ids", &LLMInferenceRuntime::ChoiceScores::choiceIds)
        .def_readonly("output_indices", &LLMInferenceRuntime::ChoiceScores::outputIndices)
        .def_readonly("scores", &LLMInferenceRuntime::ChoiceScores::scores)
        .def_readonly("full_logits", &LLMInferenceRuntime::ChoiceScores::fullLogits)
        .def_readonly("label_mass", &LLMInferenceRuntime::ChoiceScores::labelMass)
        .def_readonly("output_probabilities", &LLMInferenceRuntime::ChoiceScores::outputProbabilities)
        .def_readonly("output_ranks", &LLMInferenceRuntime::ChoiceScores::outputRanks)
        .def_readonly("reused_input_tokens", &LLMInferenceRuntime::ChoiceScores::reusedInputTokens)
        .def_readonly("computed_input_tokens", &LLMInferenceRuntime::ChoiceScores::computedInputTokens)
        .def_readonly("rollback_prefix_tokens", &LLMInferenceRuntime::ChoiceScores::rollbackPrefixTokens)
        .def_readonly("synchronized_seconds", &LLMInferenceRuntime::ChoiceScores::synchronizedSeconds);

    py::class_<LLMInferenceRuntime::PreparedTokenOutput>(m, "PreparedTokenOutput")
        .def_readonly("token_ids", &LLMInferenceRuntime::PreparedTokenOutput::tokenIds)
        .def_readonly("text", &LLMInferenceRuntime::PreparedTokenOutput::text)
        .def_readonly("emitted_tokens", &LLMInferenceRuntime::PreparedTokenOutput::emittedTokens)
        .def_readonly("remaining_tokens", &LLMInferenceRuntime::PreparedTokenOutput::remainingTokens)
        .def_readonly("reached_eos", &LLMInferenceRuntime::PreparedTokenOutput::reachedEos);

    py::class_<LLMInferenceRuntime::DraftVerificationResult>(m, "DraftVerificationResult")
        .def_readonly("paused", &LLMInferenceRuntime::DraftVerificationResult::paused)
        .def_readonly("lease", &LLMInferenceRuntime::DraftVerificationResult::lease)
        .def_readonly("reused_input_tokens", &LLMInferenceRuntime::DraftVerificationResult::reusedInputTokens)
        .def_readonly("computed_input_tokens", &LLMInferenceRuntime::DraftVerificationResult::computedInputTokens)
        .def_readonly("verified_positions", &LLMInferenceRuntime::DraftVerificationResult::verifiedPositions)
        .def_readonly("rejected_index", &LLMInferenceRuntime::DraftVerificationResult::rejectedIndex)
        .def_readonly("verification_seconds", &LLMInferenceRuntime::DraftVerificationResult::verificationSeconds)
        .def_readonly("continuation_seconds", &LLMInferenceRuntime::DraftVerificationResult::continuationSeconds)
        .def_readonly("cancelled", &LLMInferenceRuntime::DraftVerificationResult::cancelled)
        .def_readonly("resumable", &LLMInferenceRuntime::DraftVerificationResult::resumable)
        .def_readonly("verified_only", &LLMInferenceRuntime::DraftVerificationResult::verifiedOnly)
        .def_readonly("accepted_ids", &LLMInferenceRuntime::DraftVerificationResult::acceptedIds)
        .def_readonly("output_ids", &LLMInferenceRuntime::DraftVerificationResult::outputIds)
        .def_readonly("ranks", &LLMInferenceRuntime::DraftVerificationResult::ranks)
        .def_readonly("top_ids", &LLMInferenceRuntime::DraftVerificationResult::topIds)
        .def_readonly("logits", &LLMInferenceRuntime::DraftVerificationResult::logits)
        .def_readonly("accepted_text", &LLMInferenceRuntime::DraftVerificationResult::acceptedText)
        .def_readonly("output_text", &LLMInferenceRuntime::DraftVerificationResult::outputText)
        .def_readonly("prompt_tokens", &LLMInferenceRuntime::DraftVerificationResult::promptTokens)
        .def_readonly("written_kv", &LLMInferenceRuntime::DraftVerificationResult::writtenKV)
        .def_readonly("vocab_size", &LLMInferenceRuntime::DraftVerificationResult::vocabSize)
        .def_readonly("eos_id", &LLMInferenceRuntime::DraftVerificationResult::eosId)
        .def_readwrite("output_tokens_emitted", &LLMInferenceRuntime::DraftVerificationResult::outputTokensEmitted)
        .def_readwrite("pending_output_bytes", &LLMInferenceRuntime::DraftVerificationResult::pendingOutputBytes);

    // ========================================================================
    // Profiling
    // ========================================================================
    m.def("set_profiling_enabled", &setProfilingEnabled, py::arg("enabled"),
        "Enable or disable profiling data collection");
    m.def("get_profiling_enabled", &getProfilingEnabled, "Check if profiling is currently enabled");

    // ========================================================================
    // Metrics
    // ========================================================================
    py::class_<metrics::LLMPrefillMetrics>(m, "LLMPrefillMetrics")
        .def_readonly("reused_tokens", &metrics::LLMPrefillMetrics::reusedTokens)
        .def_readonly("computed_tokens", &metrics::LLMPrefillMetrics::computedTokens)
        .def("get_total_runs", &metrics::LLMPrefillMetrics::getTotalRuns);

    py::class_<metrics::LLMGenerationMetrics>(m, "LLMGenerationMetrics")
        .def_readonly("generated_tokens", &metrics::LLMGenerationMetrics::generatedTokens)
        .def("get_total_runs", &metrics::LLMGenerationMetrics::getTotalRuns);

    py::class_<metrics::SpecDecodeGenerationMetrics>(m, "SpecDecodeGenerationMetrics")
        .def_readonly("total_iterations", &metrics::SpecDecodeGenerationMetrics::totalIterations)
        .def_readonly("total_generated_tokens", &metrics::SpecDecodeGenerationMetrics::totalGeneratedTokens)
        .def("get_total_runs", &metrics::SpecDecodeGenerationMetrics::getTotalRuns);

    py::class_<metrics::MultimodalMetrics>(m, "MultimodalMetrics")
        .def_readonly("total_images", &metrics::MultimodalMetrics::totalImages)
        .def_readonly("total_image_tokens", &metrics::MultimodalMetrics::totalImageTokens)
        .def("get_total_runs", &metrics::MultimodalMetrics::getTotalRuns);

    // ========================================================================
    // Image utilities
    // ========================================================================
    py::class_<imageUtils::ImageData>(m, "ImageData")
        .def(py::init<>())
        .def_readonly("width", &imageUtils::ImageData::width)
        .def_readonly("height", &imageUtils::ImageData::height)
        .def_readonly("channels", &imageUtils::ImageData::channels);

    m.def("load_image_from_path", &loadImageFromPath, py::arg("path"), "Load image from file path");
    m.def("load_image_from_bytes", &loadImageFromBytes, py::arg("data"), "Load image from bytes");

    // ========================================================================
    // Message structures
    // ========================================================================
    py::class_<Message::MessageContent>(m, "MessageContent")
        .def(py::init<>())
        .def(py::init([](std::string const& type, std::string const& content) {
            Message::MessageContent mc;
            mc.type = type;
            mc.content = content;
            return mc;
        }),
            py::arg("type"), py::arg("content"))
        .def_readwrite("type", &Message::MessageContent::type)
        .def_readwrite("content", &Message::MessageContent::content);

    py::class_<Message>(m, "Message")
        .def(py::init<>())
        .def(py::init([](std::string const& role, std::vector<Message::MessageContent> const& contents) {
            Message msg;
            msg.role = role;
            msg.contents = contents;
            return msg;
        }),
            py::arg("role"), py::arg("contents"))
        .def_readwrite("role", &Message::role)
        .def_readwrite("contents", &Message::contents);

    m.def(
        "create_text_message",
        [](std::string const& role, std::string const& text) {
            Message msg;
            msg.role = role;
            Message::MessageContent content;
            content.type = "text";
            content.content = text;
            msg.contents.push_back(content);
            return msg;
        },
        py::arg("role"), py::arg("text"), "Create a simple text message");

    // ========================================================================
    // Request / Response
    // ========================================================================
    py::class_<LLMGenerationRequest::FormattedRequest>(m, "FormattedRequest")
        .def(py::init<>())
        .def_readwrite("formatted_system_prompt", &LLMGenerationRequest::FormattedRequest::formattedSystemPrompt)
        .def_readwrite("formatted_complete_request", &LLMGenerationRequest::FormattedRequest::formattedCompleteRequest);

    py::class_<LLMGenerationRequest::Request>(m, "Request")
        .def(py::init<>())
        .def(py::init([](std::vector<Message> const& messages) {
            LLMGenerationRequest::Request req;
            req.messages = messages;
            return req;
        }),
            py::arg("messages"))
        .def_readwrite("messages", &LLMGenerationRequest::Request::messages)
        .def_readwrite("image_buffers", &LLMGenerationRequest::Request::imageBuffers)
        .def_readwrite("stop_strings", &LLMGenerationRequest::Request::stopStrings);

    // ========================================================================
    // Streaming
    // ========================================================================
    py::enum_<FinishReason>(m, "FinishReason")
        .value("NOT_FINISHED", FinishReason::kNotFinished)
        .value("END_ID", FinishReason::kEndId)
        .value("LENGTH", FinishReason::kLength)
        .value("CANCELLED", FinishReason::kCancelled)
        .value("ERROR", FinishReason::kError)
        .value("STOP_WORDS", FinishReason::kStopWords);

    py::class_<StreamChunk>(m, "StreamChunk")
        .def(py::init<>())
        .def_readonly("token_ids", &StreamChunk::tokenIds)
        .def_readonly("text", &StreamChunk::text)
        .def_readonly("finished", &StreamChunk::finished)
        .def_readonly("reason", &StreamChunk::reason);

    py::class_<StreamChannel, std::shared_ptr<StreamChannel>>(m, "StreamChannel")
        .def_static("create", &StreamChannel::create)
        .def("try_pop", &StreamChannel::tryPop)
        .def(
            "wait_pop",
            [](StreamChannel& self, int64_t timeoutMs) { return self.waitPop(std::chrono::milliseconds{timeoutMs}); },
            py::arg("timeout_ms"), py::call_guard<py::gil_scoped_release>())
        .def("is_finished", &StreamChannel::isFinished)
        .def("get_reason", &StreamChannel::getReason)
        .def("is_cancelled", &StreamChannel::isCancelled)
        .def("cancel", &StreamChannel::cancel)
        .def("set_stream_interval", &StreamChannel::setStreamInterval, py::arg("n"))
        .def("get_stream_interval", &StreamChannel::getStreamInterval)
        .def("set_skip_special_tokens", &StreamChannel::setSkipSpecialTokens, py::arg("skip"))
        .def("get_skip_special_tokens", &StreamChannel::getSkipSpecialTokens);

    // ========================================================================
    // Request / Response (continued)
    // ========================================================================
    py::class_<LLMGenerationRequest>(m, "LLMGenerationRequest")
        .def(py::init<>())
        .def_readwrite("requests", &LLMGenerationRequest::requests)
        .def_readwrite("formatted_requests", &LLMGenerationRequest::formattedRequests)
        .def_readwrite("temperature", &LLMGenerationRequest::temperature)
        .def_readwrite("top_p", &LLMGenerationRequest::topP)
        .def_readwrite("top_k", &LLMGenerationRequest::topK)
        .def_readwrite("max_generate_length", &LLMGenerationRequest::maxGenerateLength)
        .def_readwrite("lora_weights_name", &LLMGenerationRequest::loraWeightsName)
        .def_readwrite("save_system_prompt_kv_cache", &LLMGenerationRequest::saveSystemPromptKVCache)
        .def_readwrite("apply_chat_template", &LLMGenerationRequest::applyChatTemplate)
        .def_readwrite("add_generation_prompt", &LLMGenerationRequest::addGenerationPrompt)
        .def_readwrite("enable_thinking", &LLMGenerationRequest::enableThinking)
        .def_readwrite("disable_spec_decode", &LLMGenerationRequest::disableSpecDecode)
        .def_readwrite("stream_channels", &LLMGenerationRequest::streamChannels);

    py::class_<LLMGenerationResponse>(m, "LLMGenerationResponse")
        .def(py::init<>())
        .def_readwrite("output_ids", &LLMGenerationResponse::outputIds)
        .def_readwrite("output_texts", &LLMGenerationResponse::outputTexts)
        .def_readonly("finish_reasons", &LLMGenerationResponse::finishReasons);

    // ========================================================================
    // Runtime: unified (vanilla + Eagle speculative decoding)
    // ========================================================================
    py::class_<PyLLMRuntime>(m, "LLMRuntime",
        "Unified LLM inference runtime. Supports both vanilla decoding and Eagle speculative decoding.")
        .def(py::init<std::string const&, std::string const&, std::unordered_map<std::string, std::string> const&>(),
            py::arg("engine_dir"), py::arg("multimodal_engine_dir") = "",
            py::arg("lora_weights_map") = std::unordered_map<std::string, std::string>{},
            "Construct for vanilla (non-speculative) decoding")
        .def(py::init<std::string const&, std::string const&, std::unordered_map<std::string, std::string> const&,
                 int32_t, int32_t, int32_t>(),
            py::arg("engine_dir"), py::arg("multimodal_engine_dir"), py::arg("lora_weights_map"),
            py::arg("draft_top_k"), py::arg("draft_step"), py::arg("verify_tree_size"),
            "Construct for Eagle speculative decoding")
        .def("handle_request", &PyLLMRuntime::handleRequest, py::arg("request"),
            py::call_guard<py::gil_scoped_release>(), "Process a generation request and return the response")
        .def("capture_decoding_cuda_graph", &PyLLMRuntime::captureDecodingCudaGraph,
            "Capture CUDA graphs for optimized decoding")
        .def("save_system_prompt_kv_cache", &PyLLMRuntime::saveSystemPromptKVCache, py::arg("prompt"),
            py::arg("lora_weights_name") = "", "Pre-generate and cache system prompt KV cache")
        .def("enable_active_cache", &PyLLMRuntime::enableActiveCache, py::arg("enabled"))
        .def("score_choices", &PyLLMRuntime::scoreChoices, py::arg("request"), py::arg("choices"),
            py::arg("diagnostic_full_logits") = false, py::call_guard<py::gil_scoped_release>(),
            "Experimental last-position raw scores; one prefill, no sampling; invalidates active/prepared KV")
        .def("score_choices_branch", &PyLLMRuntime::scoreChoicesBranch, py::arg("request"), py::arg("base_request"),
            py::arg("choices"), py::arg("diagnostic_full_logits") = false,
            py::call_guard<py::gil_scoped_release>(), "Temporary readout with exact-prefix reuse and logical rollback")
        .def("invalidate_active_cache", &PyLLMRuntime::invalidateActiveCache)
        .def("count_input_tokens", &PyLLMRuntime::countInputTokens, py::arg("messages"))
        .def("prewarm_system_message", &PyLLMRuntime::prewarmSystemMessage, py::arg("persona"),
            py::call_guard<py::gil_scoped_release>())
        .def("verify_draft", &PyLLMRuntime::verifyDraft, py::arg("request"), py::arg("candidate_ids"),
            py::arg("accept_top_k") = 3, py::arg("diagnostic_forced_prefix") = std::vector<int32_t>{},
            py::arg("diagnostic_sequential") = false, py::arg("stream_output") = false,
            py::call_guard<py::gil_scoped_release>())
        .def("verify_draft_only", &PyLLMRuntime::verifyDraftOnly, py::arg("request"),
            py::arg("candidate_ids"), py::arg("accept_top_k") = 3,
            py::call_guard<py::gil_scoped_release>())
        .def("prepare_candidate", &PyLLMRuntime::prepareCandidate,py::arg("request"),py::arg("ids"),
            py::arg("accept_top_k")=3,py::call_guard<py::gil_scoped_release>())
        .def("output_prepared_tokens", &PyLLMRuntime::outputPreparedTokens, py::arg("state"), py::arg("count"),
            py::call_guard<py::gil_scoped_release>(), "Consume a prepared token slice without model inference")
        .def("resume_prepared", &PyLLMRuntime::resumePrepared,py::arg("state"),py::arg("budget"),py::arg("channel"),
            py::arg("temperature")=1.0f, py::arg("top_p")=1.0f, py::arg("top_k")=1,
            py::arg("stream_output")=true, py::arg("pause_at_budget")=false,
            py::call_guard<py::gil_scoped_release>())
        .def("active_lease", &PyLLMRuntime::activeLease)
        .def("discard_prepared", &PyLLMRuntime::discardPrepared)
        .def("get_last_prefill_tokens", &PyLLMRuntime::getLastPrefillTokens)
        .def("has_draft_model", &PyLLMRuntime::hasDraftModel, "Check if speculative decoding draft model is loaded")
        .def("get_prefill_metrics", &PyLLMRuntime::getPrefillMetrics, py::return_value_policy::reference_internal)
        .def("get_generation_metrics", &PyLLMRuntime::getGenerationMetrics, py::return_value_policy::reference_internal)
        .def("get_spec_decode_generation_metrics", &PyLLMRuntime::getSpecDecodeGenerationMetrics,
            py::return_value_policy::reference_internal)
        .def("get_eagle_generation_metrics", &PyLLMRuntime::getSpecDecodeGenerationMetrics,
            py::return_value_policy::reference_internal) // deprecated alias
        .def("get_multimodal_metrics", &PyLLMRuntime::getMultimodalMetrics);

    // ========================================================================
    // Builder: LLM
    m.def(
        "create_generation_request",
        [](std::vector<std::vector<Message>> const& batchMessages, float temperature, float topP, int64_t topK,
            int64_t maxGenerateLength, bool applyChatTemplate, bool addGenerationPrompt, bool enableThinking,
            std::string const& loraWeightsName, bool saveSystemPromptKvCache, bool disableSpecDecode) {
            LLMGenerationRequest request;
            request.temperature = temperature;
            request.topP = topP;
            request.topK = topK;
            request.maxGenerateLength = maxGenerateLength;
            request.applyChatTemplate = applyChatTemplate;
            request.addGenerationPrompt = addGenerationPrompt;
            request.enableThinking = enableThinking;
            request.loraWeightsName = loraWeightsName;
            request.saveSystemPromptKVCache = saveSystemPromptKvCache;
            request.disableSpecDecode = disableSpecDecode;

            for (auto const& messages : batchMessages)
            {
                LLMGenerationRequest::Request req;
                req.messages = messages;
                request.requests.push_back(std::move(req));
            }
            return request;
        },
        py::arg("batch_messages"), py::arg("temperature") = 1.0f, py::arg("top_p") = 0.8f, py::arg("top_k") = 50,
        py::arg("max_generate_length") = 256, py::arg("apply_chat_template") = true,
        py::arg("add_generation_prompt") = true, py::arg("enable_thinking") = false, py::arg("lora_weights_name") = "",
        py::arg("save_system_prompt_kv_cache") = false, py::arg("disable_spec_decode") = false,
        "Create a generation request from a batch of message lists.");
}
