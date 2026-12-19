#pragma once
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace sensevoice {
inline void CheckCuda(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline void Require(bool ok,const std::string& msg){if(!ok)throw std::runtime_error(msg);}
class Logger:public nvinfer1::ILogger {
 public:void log(Severity s,const char* msg) noexcept override {if(s<=Severity::kINFO)std::cerr<<"[TensorRT] "<<msg<<'\n';}
};
// Handles intentionally remain loaded for the process lifetime: plugin vtables may
// be referenced by engines, runtimes, and TensorRT's global plugin registry.
inline void LoadPlugins(const std::vector<std::string>& paths){for(const auto& p:paths)if(!dlopen(p.c_str(),RTLD_NOW|RTLD_GLOBAL))throw std::runtime_error("dlopen "+p+": "+dlerror());}
inline void InitBuiltinPlugins(nvinfer1::ILogger& logger){
 using Init=bool(*)(void*,const char*);
 auto init=reinterpret_cast<Init>(dlsym(RTLD_DEFAULT,"initLibNvInferPlugins"));
 if(!init){void* lib=dlopen("libnvinfer_plugin.so.10",RTLD_NOW|RTLD_GLOBAL);if(lib)init=reinterpret_cast<Init>(dlsym(lib,"initLibNvInferPlugins"));}
 Require(init && init(&logger,""),"Cannot initialize TensorRT builtin plugins");
}
inline std::vector<char> ReadBinary(const std::string& p,size_t cap=size_t(16)*1024*1024*1024){
 std::ifstream f(p,std::ios::binary|std::ios::ate);Require(bool(f),"Cannot open "+p);auto n=f.tellg();
 Require(n>0 && uint64_t(n)<=cap,"Invalid/oversized file "+p);std::vector<char>b(static_cast<size_t>(n));f.seekg(0);Require(bool(f.read(b.data(),b.size())),"Failed reading "+p);return b;
}
inline std::string Dtype(nvinfer1::DataType t){using T=nvinfer1::DataType;switch(t){case T::kFLOAT:return "float32";case T::kHALF:return "float16";case T::kBF16:return "bfloat16";case T::kINT32:return "int32";case T::kINT64:return "int64";default:return "unsupported";}}
inline size_t ElementBytes(nvinfer1::DataType t){using T=nvinfer1::DataType;switch(t){case T::kFLOAT:case T::kINT32:return 4;case T::kHALF:case T::kBF16:return 2;case T::kINT64:return 8;default:throw std::runtime_error("Unsupported tensor dtype");}}
inline size_t Volume(nvinfer1::Dims d){size_t n=1;Require(d.nbDims>=0,"Unresolved tensor rank");for(int i=0;i<d.nbDims;++i){Require(d.d[i]>0 && size_t(d.d[i])<=size_t(1)<<30,"Unresolved/invalid tensor dimension");Require(n<=(size_t(1)<<30)/size_t(d.d[i]),"Tensor volume exceeds allocation bound");n*=d.d[i];}return n;}
struct DeviceBuffer {
 void* data=nullptr;size_t bytes=0;
 DeviceBuffer()=default;DeviceBuffer(const DeviceBuffer&)=delete;DeviceBuffer&operator=(const DeviceBuffer&)=delete;
 ~DeviceBuffer(){if(data)cudaFree(data);}
 void Resize(size_t n){Require(n>0 && n<=size_t(2)*1024*1024*1024,"Device buffer exceeds 2GiB bound");if(n<=bytes)return;if(data){CheckCuda(cudaFree(data));data=nullptr;bytes=0;}CheckCuda(cudaMalloc(&data,n));bytes=n;}
};
struct Stream {cudaStream_t value=nullptr;Stream(){CheckCuda(cudaStreamCreate(&value));}~Stream(){if(value)cudaStreamDestroy(value);}operator cudaStream_t()const{return value;}};
}
