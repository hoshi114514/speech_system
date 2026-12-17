# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(cosyvoice_native LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

foreach(required IN ITEMS
    "${LLM_SDK_DIR}/cpp/runtime/exec/engineExecutor.cpp"
    "${LLM_SDK_DIR}/cpp/runtime/preprocess/stepPreparer.h"
    "${LLM_SDK_DIR}/3rdParty/nlohmannJson/include/nlohmann/json.hpp"
    "${EDGELLM_KERNEL_LIB}" "${EDGELLM_PLUGIN_PATH}")
    if(NOT EXISTS "${required}")
        message(FATAL_ERROR "Missing build input: ${required}. Use SDK source and matching prebuilt kernels/plugin.")
    endif()
endforeach()
find_path(TRT_INCLUDE_DIR NvInfer.h
    HINTS "${TRT_PACKAGE_DIR}/include" "${TRT_PACKAGE_DIR}/include/${CMAKE_LIBRARY_ARCHITECTURE}"
    REQUIRED)
find_library(TRT_LIBRARY NAMES nvinfer libnvinfer.so.10
    HINTS "${TRT_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

# SDK kernels are supplied once, using the same kernels-only build as Qwen.
file(GLOB_RECURSE SDK_CPP CONFIGURE_DEPENDS
    "${LLM_SDK_DIR}/cpp/common/*.cpp"
    "${LLM_SDK_DIR}/cpp/runtime/*.cpp"
    "${LLM_SDK_DIR}/cpp/tokenizer/*.cpp"
    "${LLM_SDK_DIR}/cpp/sampler/*.cpp"
    "${LLM_SDK_DIR}/cpp/multimodal/*.cpp"
    "${LLM_SDK_DIR}/cpp/action/*.cpp"
    "${LLM_SDK_DIR}/cpp/profiling/*.cpp")
file(GLOB SAMPLER_CU CONFIGURE_DEPENDS "${LLM_SDK_DIR}/cpp/sampler/*.cu")
list(FILTER SDK_CPP EXCLUDE REGEX "/legacy/|qwen3OmniTTSRuntime.cpp$")

add_library(edgellm_kernels STATIC IMPORTED)
set_target_properties(edgellm_kernels PROPERTIES
    IMPORTED_LOCATION "${EDGELLM_KERNEL_LIB}"
    IMPORTED_LINK_INTERFACE_LANGUAGES CUDA)
add_library(cosyEdgeAppend SHARED src/edgeBridge.cpp ${SDK_CPP} ${SAMPLER_CU})
target_include_directories(cosyEdgeAppend PRIVATE
    "${LLM_SDK_DIR}/cpp" "${LLM_SDK_DIR}/examples/multimodal"
    "${LLM_SDK_DIR}/3rdParty/nlohmannJson/include"
    "${LLM_SDK_DIR}/3rdParty/stb" "${TRT_INCLUDE_DIR}")
target_compile_options(cosyEdgeAppend PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
target_link_libraries(cosyEdgeAppend PRIVATE edgellm_kernels "${TRT_LIBRARY}"
    CUDA::cudart CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS})
target_link_options(cosyEdgeAppend PRIVATE
    -Wl,-z,defs -Wl,--exclude-libs,ALL -Wl,-Bsymbolic
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
set_property(TARGET cosyEdgeAppend APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
set_target_properties(cosyEdgeAppend PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build/lib"
    BUILD_RPATH "$ORIGIN;${TRT_LIB_DIR}")

# Workers use SDK tokenizer utilities directly; they must not depend on private
# C++ symbols from the bridge, whose public ABI is restricted to cv*.
add_library(cosyvoice_tokenizer STATIC
    "${LLM_SDK_DIR}/cpp/tokenizer/preTokenizer.cpp"
    "${LLM_SDK_DIR}/cpp/tokenizer/tokenizerUtils.cpp"
    "${LLM_SDK_DIR}/cpp/tokenizer/unicodeData.cpp"
    "${LLM_SDK_DIR}/cpp/common/stringUtils.cpp"
    "${LLM_SDK_DIR}/cpp/common/utf8.cpp")
target_include_directories(cosyvoice_tokenizer PRIVATE
    "${LLM_SDK_DIR}/cpp" "${LLM_SDK_DIR}/3rdParty/nlohmannJson/include"
    "${TRT_INCLUDE_DIR}")
target_link_libraries(cosyvoice_tokenizer PRIVATE CUDA::cudart)

foreach(worker IN ITEMS duplex acoustic tokenize)
    add_executable(${worker} "src/${worker}.cpp")
    target_include_directories(${worker} PRIVATE include
        "${LLM_SDK_DIR}/cpp" "${LLM_SDK_DIR}/3rdParty/nlohmannJson/include"
        "${TRT_INCLUDE_DIR}")
    target_link_libraries(${worker} PRIVATE "${TRT_LIBRARY}" CUDA::cudart
        Threads::Threads ${CMAKE_DL_LIBS})
    if(NOT worker STREQUAL "acoustic")
        target_link_libraries(${worker} PRIVATE cosyEdgeAppend cosyvoice_tokenizer)
    endif()
    set_target_properties(${worker} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build/bin"
        BUILD_RPATH "$ORIGIN/../lib;${TRT_LIB_DIR}")
endforeach()

add_custom_target(cosyvoice_plugin ALL
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/build/lib"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${EDGELLM_PLUGIN_PATH}"
        "${CMAKE_CURRENT_SOURCE_DIR}/build/lib/libNvInfer_edgellm_plugin.so"
    VERBATIM)
