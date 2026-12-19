#include "sensevoice/argmax.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <vector>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <cmath>
void Check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>T Convert(float v){return T(v);}
template<> __half Convert(float v){return __float2half(v);}
template<> __nv_bfloat16 Convert(float v){return __float2bfloat16(v);}
template<class T>void Test(int type,int vocab){
 const int frames=3;std::vector<T> data(size_t(frames)*vocab);
 for(int r=0;r<frames;++r)for(int c=0;c<vocab;++c)data[size_t(r)*vocab+c]=Convert<T>(-float(c%23)-1);
 int best=vocab-1;data[best]=Convert<T>(10);data[0]=Convert<T>(10); // tied, choose 0
 data[size_t(vocab)+best]=Convert<T>(20);
 data[size_t(vocab)*2]=Convert<T>(std::numeric_limits<float>::quiet_NaN()); // padded invalid ignored
 T* input=nullptr;int *ids=nullptr,*length=nullptr,*status=nullptr;cudaStream_t stream;
 Check(cudaStreamCreate(&stream));Check(cudaMalloc(&input,data.size()*sizeof(T)));Check(cudaMalloc(&ids,frames*4));Check(cudaMalloc(&length,4));Check(cudaMalloc(&status,4));
 Check(cudaMemcpy(input,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
 auto run=[&](int valid){Check(cudaMemcpy(length,&valid,4,cudaMemcpyHostToDevice));Check(sensevoice::LaunchArgmax(input,type,frames,vocab,length,ids,status,stream));Check(cudaStreamSynchronize(stream));int s;Check(cudaMemcpy(&s,status,4,cudaMemcpyDeviceToHost));return s;};
 if(run(2)!=0)throw std::runtime_error("Padding NaN incorrectly rejected");
 int out[3];Check(cudaMemcpy(out,ids,12,cudaMemcpyDeviceToHost));if(out[0]!=0||out[1]!=best)throw std::runtime_error("Argmax/tie mismatch");
 if(!(run(3)&1))throw std::runtime_error("Valid NaN missed");
 if(!(run(4)&2))throw std::runtime_error("Invalid length missed");
 data[0]=Convert<T>(std::numeric_limits<float>::infinity());Check(cudaMemcpy(input,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
 if(!(run(1)&1))throw std::runtime_error("Inf missed");
 if(run(0)!=0)throw std::runtime_error("Zero valid frames failed");
 Check(cudaFree(input));Check(cudaFree(ids));Check(cudaFree(length));Check(cudaFree(status));Check(cudaStreamDestroy(stream));
}
int main(){try{for(int n:{1,31,257,25055}){Test<float>(0,n);Test<__half>(1,n);Test<__nv_bfloat16>(2,n);}std::cout<<"GPU argmax FP32/FP16/BF16, ties, odd vocab, padded NaN, valid NaN/Inf and length tests passed\n";}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
