# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(cosyvoice_native LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(NOT EDGELLM_KERNEL_LIB STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/build/edgellm-sdk/cpp/libedgellmKernels.a"
    OR NOT EDGELLM_PLUGIN_PATH STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/build/edgellm-sdk/libNvInfer_edgellm_plugin.so")
    message(FATAL_ERROR "Kernels/plugin must come from this component's fresh SDK build, not an old library")
endif()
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

# SDK kernels are freshly built in this component's private build directory.
# Build the pinned SDK llm_build frontend and builder sources here as well.
# Its CLI has no thread/workspace switches; apply only those two resource bounds
# to a generated copy of builderUtils.cpp, leaving the SDK checkout clean.
file(READ "${LLM_SDK_DIR}/cpp/builder/builderUtils.cpp" BUILDER_UTILS)
set(BUILDER_HOOK "    // Create network definition with strongly typed flag")
set(CONFIG_HOOK "    return config;\n}")
foreach(HOOK IN ITEMS "${BUILDER_HOOK}" "${CONFIG_HOOK}")
    string(FIND "${BUILDER_UTILS}" "${HOOK}" HOOK_POSITION)
    if(HOOK_POSITION EQUAL -1)
        message(FATAL_ERROR "Pinned builder resource-bound hook missing; do not build unbounded")
    endif()
endforeach()
string(REPLACE "${BUILDER_HOOK}"
    "    builder->setMaxThreads(4);\n${BUILDER_HOOK}" BUILDER_UTILS "${BUILDER_UTILS}")
string(REPLACE "${CONFIG_HOOK}"
    "    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, size_t{2} << 30);\n${CONFIG_HOOK}"
    BUILDER_UTILS "${BUILDER_UTILS}")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/builderUtils.cpp" "${BUILDER_UTILS}")
find_library(TRT_ONNX_LIBRARY NAMES nvonnxparser libnvonnxparser.so.10
    HINTS "${TRT_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
file(GLOB BUILDER_CPP CONFIGURE_DEPENDS "${LLM_SDK_DIR}/cpp/builder/*.cpp")
list(FILTER BUILDER_CPP EXCLUDE REGEX "/builderUtils.cpp$")
file(GLOB_RECURSE BUILDER_COMMON CONFIGURE_DEPENDS "${LLM_SDK_DIR}/cpp/common/*.cpp")
add_executable(llm_build "${LLM_SDK_DIR}/examples/llm/llm_build.cpp"
    ${BUILDER_CPP} ${BUILDER_COMMON} "${CMAKE_CURRENT_BINARY_DIR}/generated/builderUtils.cpp")
target_include_directories(llm_build PRIVATE "${LLM_SDK_DIR}/cpp"
    "${LLM_SDK_DIR}/cpp/builder" "${LLM_SDK_DIR}/examples/multimodal"
    "${LLM_SDK_DIR}/3rdParty/stb" "${LLM_SDK_DIR}/3rdParty/nlohmannJson/include" "${TRT_INCLUDE_DIR}")
target_link_libraries(llm_build PRIVATE "${TRT_LIBRARY}" "${TRT_ONNX_LIBRARY}"
    CUDA::cudart CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(llm_build PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build/bin"
    BUILD_RPATH "$ORIGIN/../lib;${TRT_LIB_DIR}")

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

# Fail during configuration if the source package is incomplete, rather than
# discovering missing local headers after an expensive SDK build.
foreach(header IN ITEMS common.h support.h runtime_config.h session.h tokenizer.h)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/${header}")
        message(FATAL_ERROR "Missing component header: ${CMAKE_CURRENT_SOURCE_DIR}/include/${header}. Update the complete cosyvoice source package.")
    endif()
endforeach()
foreach(worker IN ITEMS duplex acoustic tokenize)
    add_executable(${worker} "src/${worker}.cpp")
    target_include_directories(${worker} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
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
