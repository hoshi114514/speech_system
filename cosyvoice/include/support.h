#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <nlohmann/json.hpp>
#include "tokenizer/tokenizer.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <filesystem>
using J=nlohmann::json;
namespace fs=std::filesystem;
extern "C" void nativeUpdate(const void*,const void*,void*,int,int,cudaStream_t);
extern "C"  {
    void* cvCreate(const char*,const char*,void*);
    const char* cvError();
    int cvSessionStart(void*,void*);
    int cvSessionLength(void*,void*);
    int cvAppendEmbeddings(void*,void*,int,void*,void*);
    int cvPrefill(void*,void*,int,void*,void*);
    int cvDecode(void*,void*,void*,void*,int);
    void cvDestroy(void*);
    void* rasCreate(int);
    void rasDestroy(void*);
    const char* rasError();
    int rasSelect(void*,const float*,const float*,uint64_t,uint64_t,int,int,void*,float,float);
}
void require(bool b,const std::string&s) {
    if(!b)throw std::runtime_error(s);
} void ck(cudaError_t e) {
    require(e==cudaSuccess,cudaGetErrorString(e));
}
J jsonFile(const fs::path&p) {
    std::ifstream f(p);
    require(bool(f),"Cannot read "+p.string());
    J j;
    f>>j;
    return j;
}
struct Mapped  {
    void* data=MAP_FAILED;
    size_t size=0;
    J index;
    Mapped(const fs::path&bin,const fs::path&idx) {
        index=jsonFile(idx).at("tensors");
        int fd=open(bin.c_str(),O_RDONLY);
        require(fd>=0,"Cannot open "+bin.string());
        struct stat st {
        };
        if(fstat(fd,&st)) {
            close(fd);
            throw std::runtime_error("fstat failed");
        }size=st.st_size;
        data=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(data!=MAP_FAILED,"mmap failed");
        for(auto& e:index.items()) {
            auto v=e.value();
            size_t off=v.at("offset"),bytes=v.at("nbytes");
            require(off<=size&&bytes<=size-off,"Bad tensor extent");
            size_t n=1;
            for(int x:v.at("shape")) {
                require(x>0,"Invalid shape");
                n*=x;
            }auto dtype=v.at("dtype").get<std::string>();
            require(dtype=="float32"||dtype=="float16"||dtype=="int32","Bad dtype");
            require(bytes==n*(dtype=="float16"?2:4),"Bad tensor size");
        }
    }~Mapped() {
        if(data!=MAP_FAILED)munmap(data,size);
    }const void* get(const std::string&n)const {
        return (const char*)data+index.at(n).at("offset").get<size_t>();
    }std::vector<int> shape(const std::string&n)const {
        return index.at(n).at("shape").get<std::vector<int>>();
    }size_t count(const std::string&n)const {
        auto s=shape(n);
        return std::accumulate(s.begin(),s.end(),size_t(1),std::multiplies<size_t>());
    }template<class T>std::vector<T> vec(const std::string&n)const {
        auto p=(const T*)get(n);
        return  {
            p,p+count(n)
        };
    }
};
struct Buffer {
    void*p=nullptr;
    size_t bytes=0;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer&operator=(const Buffer&)=delete;
    ~Buffer() {
        if(p)cudaFree(p);
    }void resize(size_t n) {
        if(n>bytes) {
            if(p)ck(cudaFree(p));
            p=nullptr;
            bytes=0;
            ck(cudaMalloc(&p,n));
            bytes=n;
        }
    }void upload(const void*d,size_t n,cudaStream_t s) {
        resize(n);
        ck(cudaMemcpyAsync(p,d,n,cudaMemcpyHostToDevice,s));ck(cudaStreamSynchronize(s));
    }
};

#include "tokenizer.h"

#include "runtime_config.h"
