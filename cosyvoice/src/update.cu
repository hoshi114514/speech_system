#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdexcept>
__global__ void update(const float* x,const __nv_bfloat16* v,float* y,int frames,int prompt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=80*(frames-prompt);
    if(i<n) {
        int c=i/(frames-prompt),t=i%(frames-prompt);
        int j=c*frames+t+prompt;
        y[i]=x[j]+__bfloat162float(v[j]);
    }
}
extern "C" void nativeUpdate(const void*x,const void*v,void*y,int frames,int prompt,cudaStream_t s) {
    update<<<(80*(frames-prompt)+255)/256,256,0,s>>>((const float*)x,(const __nv_bfloat16*)v,(float*)y,frames,prompt);
    if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("update launch failed");
}
