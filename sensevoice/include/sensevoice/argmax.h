#pragma once
#include <cuda_runtime_api.h>
namespace sensevoice {
// dtype: 0 FP32, 1 FP16, 2 BF16. status is device int32, reset by launcher.
cudaError_t LaunchArgmax(const void* logits,int dtype,int frames,int vocab,
                         const int* valid_length,int* ids,int* status,cudaStream_t stream);
}
