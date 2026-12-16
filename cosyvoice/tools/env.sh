#!/usr/bin/env bash
# Paths are explicit inputs; no dependency on a historical experiment environment.
: "${LLM_SDK_DIR:?Set LLM_SDK_DIR to TensorRT-Edge-LLM SDK}"
: "${TRT_PACKAGE_DIR:?Set TRT_PACKAGE_DIR to TensorRT headers package}"
: "${TRT_LIB_DIR:?Set TRT_LIB_DIR to TensorRT 10.3 runtime libraries}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export LD_LIBRARY_PATH="$TRT_LIB_DIR:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
