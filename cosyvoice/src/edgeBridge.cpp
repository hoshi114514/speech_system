// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "common/tensor.h"
#include "profiling/layerProfiler.h"
#include "runtime/legacy/llmEngineRunner.h"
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
    std::unique_ptr<rt::LLMEngineRunner> runner;
    bool active{false};
    bool poisoned{false};
    int position{0};
    cudaStream_t sessionStream{};
    rt::Tensor contextMemory;
    rt::Tensor reuseLengths{rt::Coords{1}, rt::DeviceType::kCPU, nvinfer1::DataType::kINT32};
    rt::Tensor contextLengths{rt::Coords{1}, rt::DeviceType::kCPU, nvinfer1::DataType::kINT32};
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
extern "C" char const* cvEngineInspectorJson(void* handle)
{
    thread_local std::string inspectorJson;
    try
    {
        auto const& bridge = *static_cast<Bridge*>(handle);
        inspectorJson = bridge.runner->getEngineInspectorJson();
        return inspectorJson.c_str();
    }
    catch (std::exception const& error)
    {
        lastError = error.what();
        return nullptr;
    }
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
        bridge->runner = std::make_unique<rt::LLMEngineRunner>(enginePath, configPath,
            std::unordered_map<std::string, std::string>{}, stream);
        bridge->contextMemory = rt::Tensor(rt::Coords{bridge->runner->getRequiredContextMemorySize()},
            rt::DeviceType::kGPU, nvinfer1::DataType::kINT8);
        if (!bridge->runner->setContextMemory(bridge->contextMemory))
        {
            throw std::runtime_error("Cannot bind execution memory");
        }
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
        auto& b = *static_cast<Bridge*>(handle);
        auto stream = static_cast<cudaStream_t>(streamPtr);
        // Complete old work before reusing the host length storage or changing streams.
        if (b.active) { auto e = cudaStreamSynchronize(b.sessionStream);
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
        b.reuseLengths.dataPointer<int32_t>()[0] = 0;
        b.runner->getCacheManager().resetForNewSequences(b.reuseLengths, stream);
        auto e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        b.position = 0; b.active = true; b.poisoned = false; b.sessionStream = stream;
        lastError.clear(); return 0;
    } catch (std::exception const& e) { lastError=e.what(); return -1; }
}
extern "C" int cvAppendEmbeddings(void* handle, void* embeddings, int length,
    void* logits, void* streamPtr)
{
    auto& b = *static_cast<Bridge*>(handle);
    bool executing = false;
    try {
        auto c = b.runner->getEngineConfig();
        auto stream = static_cast<cudaStream_t>(streamPtr);
        if (!b.active || b.poisoned) throw std::runtime_error("Session not started or poisoned; restart required");
        if (stream != b.sessionStream) throw std::runtime_error("Session stream mismatch");
        if (!embeddings || !logits) throw std::runtime_error("Null input/output");
        if (length < 1 || length > c.maxSupportedInputLength) throw std::runtime_error("Input length out of bounds");
        if (length > c.maxKVCacheCapacity - b.position) throw std::runtime_error("KV capacity exceeded");
        rt::Tensor input(embeddings, rt::Coords{1,length,c.hiddenSize}, rt::DeviceType::kGPU,nvinfer1::DataType::kHALF);
        rt::Tensor output(logits,rt::Coords{1,c.outputVocabSize},rt::DeviceType::kGPU,nvinfer1::DataType::kFLOAT);
        executing = true;
        bool ok;
        if (length == 1) {
            ok = b.runner->executeVanillaDecodingStep(input,output,std::nullopt,stream);
        } else {
            // Length means NEW query rows, not cumulative length. The SDK binds
            // its current KV length as start index and adds query length on commit.
            b.contextLengths.dataPointer<int32_t>()[0] = length;
            ok = b.runner->executePrefillStep(input,b.contextLengths,{},output,std::nullopt,stream);
        }
        auto e = cudaStreamSynchronize(stream);
        if (!ok || e != cudaSuccess) throw std::runtime_error("Append execution failed");
        b.position += length; lastError.clear(); return 0;
    } catch (std::exception const& e) {
        if (executing) b.poisoned = true;
        lastError=e.what(); return -1;
    }
}
extern "C" int cvSessionLength(void* handle, void* streamPtr)
{
    try {
        auto& b = *static_cast<Bridge*>(handle);
        if (!b.active || b.poisoned || streamPtr != b.sessionStream) throw std::runtime_error("Invalid session");
        int actual=-1;
        auto& lengths = b.runner->getCacheManager().getKVCacheLengths();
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
