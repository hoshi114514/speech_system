#include "sensevoice/argmax.h"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <climits>
#include <cmath>
namespace sensevoice {
namespace {
template<class T> __device__ float Value(T x){return float(x);}
template<> __device__ float Value<__half>(__half x){return __half2float(x);}
template<> __device__ float Value<__nv_bfloat16>(__nv_bfloat16 x){return __bfloat162float(x);}
__device__ void Merge(float& best,int& id,float other,int other_id){
 if(other>best || (other==best && other_id<id)){best=other;id=other_id;}
}
template<class T> __global__ void Argmax(const T* logits,int frames,int vocab,const int* length,int* ids,int* status){
 int row=blockIdx.x,tid=threadIdx.x;
 int valid=*length;
 if(valid<0 || valid>frames){if(tid==0)atomicOr(status,2);return;}
 if(row>=valid){if(tid==0)ids[row]=0;return;}
 float best=-CUDART_INF_F;int id=INT_MAX;int bad=0;
 for(int col=tid;col<vocab;col+=blockDim.x){
  float x=Value(logits[size_t(row)*vocab+col]);
  if(!isfinite(x)){bad=1;continue;}
  Merge(best,id,x,col);
 }
 for(int offset=16;offset;offset/=2){
  float other=__shfl_down_sync(0xffffffff,best,offset);
  int other_id=__shfl_down_sync(0xffffffff,id,offset);
  int other_bad=__shfl_down_sync(0xffffffff,bad,offset);
  if((tid&31)+offset<32){Merge(best,id,other,other_id);bad|=other_bad;}
 }
 __shared__ float maxima[8];__shared__ int indices[8],invalid[8];
 if((tid&31)==0){maxima[tid/32]=best;indices[tid/32]=id;invalid[tid/32]=bad;}
 __syncthreads();
 if(tid<32){
  best=tid<8?maxima[tid]:-CUDART_INF_F;id=tid<8?indices[tid]:INT_MAX;bad=tid<8?invalid[tid]:0;
  for(int offset=16;offset;offset/=2){
   float other=__shfl_down_sync(0xffffffff,best,offset);
   int other_id=__shfl_down_sync(0xffffffff,id,offset);
   int other_bad=__shfl_down_sync(0xffffffff,bad,offset);
   if(tid+offset<32){Merge(best,id,other,other_id);bad|=other_bad;}
  }
  if(tid==0){ids[row]=id;if(bad)atomicOr(status,1);}
 }
}
}
cudaError_t LaunchArgmax(const void* logits,int dtype,int frames,int vocab,const int* length,int* ids,int* status,cudaStream_t stream){
 if(!logits||!length||!ids||!status||frames<1||vocab<1||dtype<0||dtype>2)return cudaErrorInvalidValue;
 auto error=cudaMemsetAsync(status,0,sizeof(int),stream);if(error!=cudaSuccess)return error;
 if(dtype==0)Argmax<<<frames,256,0,stream>>>(static_cast<const float*>(logits),frames,vocab,length,ids,status);
 else if(dtype==1)Argmax<<<frames,256,0,stream>>>(static_cast<const __half*>(logits),frames,vocab,length,ids,status);
 else Argmax<<<frames,256,0,stream>>>(static_cast<const __nv_bfloat16*>(logits),frames,vocab,length,ids,status);
 return cudaGetLastError();
}
}
