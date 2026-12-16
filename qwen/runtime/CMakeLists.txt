# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(qwen_runtime LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Python 3.10 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
if(NOT EXISTS "${QWEN_SDK_DIR}/cpp/runtime/exec/engineExecutor.cpp")
  message(FATAL_ERROR "QWEN_SDK_DIR must be the pinned pristine SDK source")
endif()
file(GLOB_RECURSE SDK_CPP "${QWEN_SDK_DIR}/cpp/common/*.cpp"
 "${QWEN_SDK_DIR}/cpp/runtime/*.cpp" "${QWEN_SDK_DIR}/cpp/tokenizer/*.cpp"
 "${QWEN_SDK_DIR}/cpp/sampler/*.cpp" "${QWEN_SDK_DIR}/cpp/multimodal/*.cpp"
 "${QWEN_SDK_DIR}/cpp/action/*.cpp" "${QWEN_SDK_DIR}/cpp/profiling/*.cpp")
file(GLOB SAMPLER_CU "${QWEN_SDK_DIR}/cpp/sampler/*.cu")
file(GLOB_RECURSE APP_CPP "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
foreach(path IN LISTS APP_CPP)
  file(RELATIVE_PATH relative "${CMAKE_CURRENT_SOURCE_DIR}/src" "${path}")
  list(REMOVE_ITEM SDK_CPP "${QWEN_SDK_DIR}/cpp/${relative}")
endforeach()
# Legacy runners do not support this engine's external AWQ inputs.
list(FILTER SDK_CPP EXCLUDE REGEX "/legacy/|qwen3OmniTTSRuntime.cpp$")
pybind11_add_module(_qwen_runtime NO_EXTRAS ${SDK_CPP} ${APP_CPP} ${SAMPLER_CU})
target_include_directories(_qwen_runtime PRIVATE include "${QWEN_SDK_DIR}/cpp"
 "${QWEN_SDK_DIR}/examples/multimodal" "${QWEN_SDK_DIR}/3rdParty/nlohmannJson/include"
 "${QWEN_SDK_DIR}/3rdParty/stb" "${TRT_PACKAGE_DIR}/include")
target_compile_options(_qwen_runtime PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden;-Wno-deprecated-declarations>)
target_compile_options(_qwen_runtime PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
target_link_directories(_qwen_runtime PRIVATE "${TRT_PACKAGE_DIR}/lib")
target_link_libraries(_qwen_runtime PRIVATE "${QWEN_KERNEL_LIBRARY}" nvinfer CUDA::cudart CUDA::cuda_driver dl)
# Keep reused SDK implementation symbols private, including archive symbols.
target_link_options(_qwen_runtime PRIVATE -Wl,--exclude-libs,ALL -Wl,-Bsymbolic "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
set_target_properties(_qwen_runtime PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
