#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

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
struct Logger:nvinfer1::ILogger {
    void log(Severity s,const char*m)noexcept override {
        if(s<=Severity::kWARNING)std::cerr<<m<<'\n';
    }
};
size_t typeSize(nvinfer1::DataType t) {
    using D=nvinfer1::DataType;
    if(t==D::kFLOAT||t==D::kINT32)return 4;
    if(t==D::kBF16||t==D::kHALF)return 2;
    throw std::runtime_error("Unsupported engine dtype");
}
struct Engine {
    inline static size_t engineLoads=0,contextCreates=0;
    Logger log;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::map<std::string,std::unique_ptr<Buffer>> buffers;
    Engine(const fs::path&p) {
        std::ifstream f(p,std::ios::binary);
        require(bool(f),"Missing engine "+p.string());
        std::vector<char>b((std::istreambuf_iterator<char>(f)), {
        });
        runtime.reset(nvinfer1::createInferRuntime(log));
        require(bool(runtime),"TRT runtime failed");
        engine.reset(runtime->deserializeCudaEngine(b.data(),b.size()));
        require(bool(engine),"Deserialize failed "+p.string());
        context.reset(engine->createExecutionContext());
        require(bool(context),"Context failed");
        ++engineLoads;++contextCreates;
        std::cerr<<"Loaded "<<p.filename()<<'\n';
    }nvinfer1::DataType dtype(const std::string&n) {
        return engine->getTensorDataType(n.c_str());
    }void shape(const std::string&n,const std::vector<int>&v) {
        nvinfer1::Dims d {
        };
        d.nbDims=v.size();
        std::copy(v.begin(),v.end(),d.d);
        auto lo=engine->getProfileShape(n.c_str(),0,nvinfer1::OptProfileSelector::kMIN),hi=engine->getProfileShape(n.c_str(),0,nvinfer1::OptProfileSelector::kMAX);
        require(lo.nbDims==d.nbDims,"Profile rank mismatch "+n);
        for(int i=0;i<d.nbDims;i++)require(d.d[i]>=lo.d[i]&&d.d[i]<=hi.d[i],"Profile exceeded for "+n+" dim "+std::to_string(i)+"="+std::to_string(d.d[i]));
        require(context->setInputShape(n.c_str(),d),"Shape failed "+n);
    }Buffer& buffer(const std::string&n) {
        auto&b=buffers[n];
        if(!b)b=std::make_unique<Buffer>();
        return *b;
    }size_t count(const std::string&n) {
        auto d=context->getTensorShape(n.c_str());
        size_t c=1;
        for(int i=0;i<d.nbDims;i++) {
            require(d.d[i]>0,"Unresolved shape "+n);
            c*=d.d[i];
        }return c;
    }void bind(const std::string&n,void*p) {
        require(context->setTensorAddress(n.c_str(),p),"Bind failed "+n);
    }void input(const std::string&n,const std::vector<int>&s,const std::vector<float>&v,cudaStream_t stream) {
        shape(n,s);
        require(count(n)==v.size(),"Input count mismatch "+n);
        auto dt=dtype(n);
        if(dt==nvinfer1::DataType::kFLOAT)buffer(n).upload(v.data(),v.size()*4,stream);
        else if(dt==nvinfer1::DataType::kBF16) {
            std::vector<__nv_bfloat16>a(v.size());
            std::transform(v.begin(),v.end(),a.begin(),[](float x) {
                return __float2bfloat16(x);
            });
            buffer(n).upload(a.data(),a.size()*2,stream);
            ck(cudaStreamSynchronize(stream));
        }else if(dt==nvinfer1::DataType::kHALF) {
            std::vector<__half>a(v.size());
            std::transform(v.begin(),v.end(),a.begin(),[](float x) {
                return __float2half(x);
            });
            buffer(n).upload(a.data(),a.size()*2,stream);
            ck(cudaStreamSynchronize(stream));
        }else throw std::runtime_error("Bad float input dtype "+n);
        bind(n,buffer(n).p);
    }void run(cudaStream_t s) {
        for(int i=0;i<engine->getNbIOTensors();i++) {
            std::string n=engine->getIOTensorName(i);
            if(engine->getTensorIOMode(n.c_str())==nvinfer1::TensorIOMode::kOUTPUT) {
                buffer(n).resize(count(n)*typeSize(dtype(n)));
                bind(n,buffer(n).p);
            }
        }require(context->enqueueV3(s),"TRT enqueue failed");
    }std::string onlyOutput() {
        std::string out;
        for(int i=0;i<engine->getNbIOTensors();i++) {
            auto n=engine->getIOTensorName(i);
            if(engine->getTensorIOMode(n)==nvinfer1::TensorIOMode::kOUTPUT) {
                require(out.empty(),"Expected single output");
                out=n;
            }
        }require(!out.empty(),"Missing output");
        return out;
    }std::vector<float> read(const std::string&n,cudaStream_t s) {
        require(dtype(n)==nvinfer1::DataType::kFLOAT,"Expected FP32 read");
        std::vector<float>v(count(n));
        ck(cudaMemcpyAsync(v.data(),buffer(n).p,v.size()*4,cudaMemcpyDeviceToHost,s));
        ck(cudaStreamSynchronize(s));
        return v;
    }
};
void raw(const fs::path&p,const std::vector<float>&v) {
    std::ofstream f(p,std::ios::binary);
    f.write((const char*)v.data(),v.size()*4);
    require(bool(f),"Write failed "+p.string());
}
void wav(const fs::path&p,const std::vector<float>&v) {
    require(v.size()<(UINT32_MAX-36)/2,"WAV too long");
    std::ofstream f(p,std::ios::binary);
    auto u16=[&](uint16_t x) {
        f.put(x&255);
        f.put(x>>8);
    };
    auto u32=[&](uint32_t x) {
        u16(x&65535);
        u16(x>>16);
    };
    f.write("RIFF",4);
    u32(36+v.size()*2);
    f.write("WAVEfmt ",8);
    u32(16);
    u16(1);
    u16(1);
    u32(24000);
    u32(48000);
    u16(2);
    u16(16);
    f.write("data",4);
    u32(v.size()*2);
    for(float x:v) {
        require(std::isfinite(x),"Nonfinite audio");
        int16_t q=std::lrint(std::clamp(x,-1.f,1.f)*32767);
        u16(q);
    }require(bool(f),"WAV write failed");
}

#include "runtime_config.h"
