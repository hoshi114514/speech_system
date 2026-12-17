// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "common/tensor.h"
#include "profiling/layerProfiler.h"
#include "runtime/config/llmEngineConfig.h"
#include "runtime/exec/engineExecutor.h"
#include "runtime/preprocess/stepPreparer.h"
#include "runtime/state/pipelineIO.h"
#include "runtime/state/sharedResources.h"
#include "runtime/state/externalWeightManager.h"
#include <cuda_runtime.h>
#include <cstdlib>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>

using namespace trt_edgellm;
namespace
{
thread_local std::string lastError;
bool envEnabled(char const* name)
{
    char const* value = std::getenv(name);
    return value != nullptr && (std::string(value) == "1" || std::string(value) == "true");
}

std::string jsonEscape(std::string const& value)
{
    std::string escaped;
    escaped.reserve(value.size() + 8);
    for (unsigned char character : value)
    {
        switch (character)
        {
        case '"': escaped += "\\\""; break;
        case '\\': escaped += "\\\\"; break;
        case '\n': escaped += "\\n"; break;
        case '\r': escaped += "\\r"; break;
        case '\t': escaped += "\\t"; break;
        default:
            if (character < 0x20)
            {
                std::ostringstream stream;
                stream << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<int>(character);
                escaped += stream.str();
            }
            else
            {
                escaped += static_cast<char>(character);
            }
        }
    }
    return escaped;
}

struct Bridge
{
    rt::LLMEngineConfig config;
    // Execution context must be destroyed before its backing memory and bindings.
    rt::Tensor contextMemory;
    std::unique_ptr<rt::SharedResources> resources;
    std::unique_ptr<rt::PipelineIO> io;
    rt::TensorMap tensorMap;
    std::unique_ptr<rt::StepPreparer> preparer;
    std::unique_ptr<rt::EngineExecutor> executor;
    bool active{false};
    bool poisoned{false};
    int position{0};
    cudaStream_t sessionStream{};
    rt::Tensor reuseLengths{rt::Coords{1}, rt::DeviceType::kCPU, nvinfer1::DataType::kINT32};
    ~Bridge()
    {
        if (sessionStream) cudaStreamSynchronize(sessionStream);
    }
};
} // namespace
extern "C" char const* cvError()
{
    return lastError.c_str();
}
extern "C" void cvLayerProfilerReset()
{
    trt_edgellm::layerProfiler::LayerProfiler::getInstance().reset();
}
extern "C" char const* cvLayerProfilerJson()
{
    thread_local std::string profileJson;
    auto const metrics = trt_edgellm::layerProfiler::LayerProfiler::getInstance().getMetrics();
    std::ostringstream stream;
    stream << std::setprecision(9) << "{\"enabled\":" << (metrics.enabled ? "true" : "false")
           << ",\"iteration_count\":" << metrics.iterationCount << ",\"layers\":[";
    for (size_t index = 0; index < metrics.layers.size(); ++index)
    {
        auto const& layer = metrics.layers[index];
        if (index != 0)
        {
            stream << ',';
        }
        stream << "{\"name\":\"" << jsonEscape(layer.name) << "\",\"times_ms\":[";
        for (size_t timeIndex = 0; timeIndex < layer.timeMs.size(); ++timeIndex)
        {
            if (timeIndex != 0)
            {
                stream << ',';
            }
            stream << layer.timeMs[timeIndex];
        }
        stream << "]}";
    }
    stream << "]}";
    profileJson = stream.str();
    return profileJson.c_str();
}
extern "C" void* cvCreate(char const* enginePath, char const* configPath, void* streamPtr)
{
    try
    {
        if (envEnabled("COSYVOICE_EDGE_LAYER_PROFILE"))
        {
            trt_edgellm::layerProfiler::enableLayerProfilers();
        }
        auto bridge = std::make_unique<Bridge>();
        auto stream = static_cast<cudaStream_t>(streamPtr);
        if (!enginePath || !configPath || !stream) throw std::runtime_error("Null engine/config/stream");
        bridge->sessionStream = stream;
        bridge->config = rt::parseEngineConfig(configPath);
        auto const& config = bridge->config;
        if (config.hiddenSize != 896 || config.outputVocabSize != 6564
            || config.maxSupportedBatchSize != 1 || config.isSpecDecodeBase
            || config.numLinearAttnLayers != 0 || config.numDeepstackFeatures != 0
            || config.maxSupportedLoraRank != 0 || config.useTrtNativeOps
            || config.ropeConfig.type == rt::RopeType::kMRope)
            throw std::runtime_error("Owned CosyVoice runtime requires the batch-1 dense plugin engine (896/6564)");
        bridge->executor = rt::EngineExecutor::createForLLM(enginePath, config);
        rt::validateAgainstEngine(config, *bridge->executor, "cosyvoice");
        bridge->resources = rt::SharedResources::createForLLM(config,
            std::unordered_map<std::string, std::string>{}, stream);
        bridge->io = std::make_unique<rt::PipelineIO>(rt::PipelineIO::createForLLM(config, stream));
        bridge->resources->externalWeightManager->load(std::filesystem::path(enginePath).parent_path(), configPath, stream);
        bridge->resources->externalWeightManager->validateAgainstEngine(*bridge->executor, "cosyvoice");
        rt::buildTensorMap(bridge->tensorMap, *bridge->io, *bridge->resources, config, 0);
        bridge->resources->externalWeightManager->registerTensorMapEntries(bridge->tensorMap);
        bridge->preparer = std::make_unique<rt::StepPreparer>(config);
        bridge->contextMemory = rt::Tensor(rt::Coords{bridge->executor->getRequiredContextMemorySize()},
            rt::DeviceType::kGPU, nvinfer1::DataType::kUINT8);
        if (!bridge->executor->setContextMemory(bridge->contextMemory))
            throw std::runtime_error("Cannot bind execution memory");
        auto const error = cudaStreamSynchronize(stream);
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
        lastError.clear();
        return bridge.release();
    }
    catch (std::exception const& error)
    {
        lastError = error.what();
        return nullptr;
    }
}
// Probe ABI: single batch, a single stream per session, no CUDA graph capture.
extern "C" int cvSessionStart(void* handle, void* streamPtr)
{
    try {
        if (!handle || !streamPtr) throw std::runtime_error("Null session/stream");
        auto& b = *static_cast<Bridge*>(handle);
        auto stream = static_cast<cudaStream_t>(streamPtr);
        b.active = false;
        b.poisoned = true;
        // Initialization and any failed append may also have pending device work.
        auto e = cudaStreamSynchronize(b.sessionStream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        b.sessionStream = stream;
        b.reuseLengths.dataPointer<int32_t>()[0] = 0;
        b.resources->cacheManagers[0]->resetForNewSequences(b.reuseLengths, stream);
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        b.position = 0; b.active = true; b.poisoned = false; b.sessionStream = stream;
        lastError.clear(); return 0;
    } catch (std::exception const& e) { lastError=e.what(); return -1; }
}
extern "C" int cvAppendEmbeddings(void* handle, void* embeddings, int length,
    void* logits, void* streamPtr)
{
    if (!handle) { lastError = "Null session"; return -1; }
    auto& b = *static_cast<Bridge*>(handle);
    bool executing = false;
    try {
        auto const& c = b.config;
        auto stream = static_cast<cudaStream_t>(streamPtr);
        if (!b.active || b.poisoned) throw std::runtime_error("Session not started or poisoned; restart required");
        if (stream != b.sessionStream) throw std::runtime_error("Session stream mismatch");
        if (!embeddings || !logits) throw std::runtime_error("Null input/output");
        if (length < 1 || length > c.maxSupportedInputLength) throw std::runtime_error("Input length out of bounds");
        if (length > c.maxKVCacheCapacity - b.position) throw std::runtime_error("KV capacity exceeded");
        auto& io = *b.io;
        auto& cache = *b.resources->cacheManagers[0];
        if (!io.inputsEmbeds.reshape({1, length, c.hiddenSize})
            || !io.outputLogits.reshape({1, c.outputVocabSize})
            || !io.outputHiddenStates.reshape({1, length, c.hiddenSize})
            || !io.hostContextLengths.reshape({1}))
            throw std::runtime_error("Cannot reshape append tensors");
        executing = true;
        auto e = cudaMemcpyAsync(io.inputsEmbeds.rawPointer(), embeddings,
            static_cast<size_t>(length) * c.hiddenSize * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        // Initial single-row warmup is prefill, not decode with an empty KV cache.
        bool const decode = length == 1 && b.position != 0;
        io.hostContextLengths.dataPointer<int32_t>()[0] = length;
        b.preparer->prepare(decode ? rt::InferencePhase::kDecode : rt::InferencePhase::kPrefill,
            1, cache, io, stream);
        auto const dims = decode ? c.decodeDims(1) : c.prefillDims(1, length, cache.getKVCacheAllEmpty());
        if (!b.executor->prepare(decode ? 1 : 0, dims, b.tensorMap, stream)
            || !b.executor->execute(stream)) throw std::runtime_error("Append execution failed");
        // Prefill contextLengths holds the NEW row count; decode commits a scalar 1.
        if (decode) cache.commitSequenceLength(1, stream);
        else cache.commitSequenceLength(io.contextLengths, stream);
        e = cudaMemcpyAsync(logits, io.outputLogits.rawPointer(),
            static_cast<size_t>(c.outputVocabSize) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        b.position += length; lastError.clear(); return 0;
    } catch (std::exception const& e) {
        if (executing) b.poisoned = true;
        lastError=e.what(); return -1;
    }
}
extern "C" int cvSessionLength(void* handle, void* streamPtr)
{
    try {
        if (!handle) throw std::runtime_error("Null session");
        auto& b = *static_cast<Bridge*>(handle);
        if (!b.active || b.poisoned || streamPtr != b.sessionStream) throw std::runtime_error("Invalid session");
        int actual=-1;
        auto& lengths = b.resources->cacheManagers[0]->getKVCacheLengths();
        auto e = cudaMemcpyAsync(&actual,lengths.rawPointer(),sizeof(actual),cudaMemcpyDeviceToHost,b.sessionStream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        e = cudaStreamSynchronize(b.sessionStream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        if (actual != b.position) { b.poisoned=true; throw std::runtime_error("KV length bookkeeping mismatch"); }
        lastError.clear(); return actual;
    } catch (std::exception const& e) { lastError=e.what(); return -1; }
}
extern "C" int cvPrefill(void* handle, void* embeddings, int length, void* logits, void* streamPtr)
{
    if (cvSessionStart(handle,streamPtr)) return -1;
    return cvAppendEmbeddings(handle,embeddings,length,logits,streamPtr);
}
extern "C" int cvDecode(void* handle, void* embeddings, void* logits, void* streamPtr, int capture)
{
    // Deliberately never capture, even when caller requests it.
    return cvAppendEmbeddings(handle,embeddings,1,logits,streamPtr);
}
extern "C" void cvDestroy(void* handle)
{
    delete static_cast<Bridge*>(handle);
}
