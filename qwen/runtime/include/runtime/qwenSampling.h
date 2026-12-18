/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <random>

namespace trt_edgellm
{
namespace rt
{
//! Return a fresh sampling seed for each draw; never reuse the SDK's default seed/offset pair.
//! Used outside captured engine graphs. Greedy decoding does not call this helper.
inline uint64_t nextQwenSamplingSeed()
{
    thread_local std::mt19937_64 generator([] {
        std::random_device entropy;
        auto const now = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        return now ^ (static_cast<uint64_t>(entropy()) << 32U) ^ static_cast<uint64_t>(entropy());
    }());
    return generator();
}
} // namespace rt
} // namespace trt_edgellm
