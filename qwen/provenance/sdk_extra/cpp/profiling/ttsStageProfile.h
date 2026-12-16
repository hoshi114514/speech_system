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

#pragma once

#include "common/checkMacros.h"
#include <chrono>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <map>
#include <nvtx3/nvToolsExt.h>
#include <string>
#include <vector>

namespace trt_edgellm
{
namespace profiling
{

class TtsRequestProfile;
inline thread_local TtsRequestProfile* gTtsRequestProfile{nullptr};

//! Exclusive module totals. CUDA intervals include stream idle time between host submissions.
struct TtsStageTotals
{
    int64_t calls{0};
    double wallMs{0.0};
    double cudaIntervalMs{0.0};
};

//! Optional per-request timing. Event results are collected after generation, without per-scope synchronization.
class TtsRequestProfile
{
public:
    TtsRequestProfile(bool enabled, char const* requestName)
        : mEnabled(enabled)
    {
        if (mEnabled)
        {
            gTtsRequestProfile = this;
            nvtxRangePushA(requestName);
        }
    }

    ~TtsRequestProfile()
    {
        finish();
    }

    //! Release profiling resources before announcing request completion to the client.
    void finish() noexcept
    {
        for (auto const& measurement : mMeasurements)
        {
            cudaEventDestroy(measurement.start);
            cudaEventDestroy(measurement.end);
        }
        mMeasurements.clear();
        if (mEnabled)
        {
            gTtsRequestProfile = nullptr;
            nvtxRangePop();
            mEnabled = false;
        }
    }

    TtsRequestProfile(TtsRequestProfile const&) = delete;
    TtsRequestProfile& operator=(TtsRequestProfile const&) = delete;

    //! Start a module interval on the current request's CUDA stream.
    size_t begin(std::string const& name, cudaStream_t stream)
    {
        mMeasurements.emplace_back();
        auto& measurement = mMeasurements.back();
        measurement.name = name;
        CUDA_CHECK(cudaEventCreate(&measurement.start));
        CUDA_CHECK(cudaEventCreate(&measurement.end));
        measurement.hostStart = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(measurement.start, stream));
        return mMeasurements.size() - 1;
    }

    //! End a module interval; defer event synchronization until collect().
    void end(size_t index, cudaStream_t stream)
    {
        auto& measurement = mMeasurements[index];
        CUDA_CHECK(cudaEventRecord(measurement.end, stream));
        measurement.wallMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - measurement.hostStart).count();
    }

    //! Collect completed stage totals, outside the measured inference interval.
    std::map<std::string, TtsStageTotals> collect() const
    {
        std::map<std::string, TtsStageTotals> totals;
        for (auto const& measurement : mMeasurements)
        {
            CUDA_CHECK(cudaEventSynchronize(measurement.end));
            float elapsedMs{0.0f};
            CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, measurement.start, measurement.end));
            auto& stage = totals[measurement.name];
            ++stage.calls;
            stage.wallMs += measurement.wallMs;
            stage.cudaIntervalMs += elapsedMs;
        }
        return totals;
    }

private:
    struct Measurement
    {
        std::string name;
        cudaEvent_t start{nullptr};
        cudaEvent_t end{nullptr};
        std::chrono::steady_clock::time_point hostStart;
        double wallMs{0.0};
    };

    bool mEnabled{false};
    std::vector<Measurement> mMeasurements;
};

//! Scoped module measurement and NVTX annotation, disabled during normal synthesis.
class TtsStageScope
{
public:
    TtsStageScope(char const* name, cudaStream_t stream)
        : mProfile(gTtsRequestProfile)
        , mStream(stream)
    {
        if (mProfile != nullptr)
        {
            nvtxRangePushA(name);
            mIndex = mProfile->begin(name, stream);
        }
    }

    ~TtsStageScope()
    {
        if (mProfile != nullptr)
        {
            mProfile->end(mIndex, mStream);
            nvtxRangePop();
        }
    }

    TtsStageScope(TtsStageScope const&) = delete;
    TtsStageScope& operator=(TtsStageScope const&) = delete;

private:
    TtsRequestProfile* mProfile{nullptr};
    cudaStream_t mStream{};
    size_t mIndex{0};
};

} // namespace profiling
} // namespace trt_edgellm
