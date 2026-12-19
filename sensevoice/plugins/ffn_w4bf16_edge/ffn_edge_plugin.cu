/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Plugin lifecycle adapted from TensorRT-Edge-LLM int4GroupwiseGemmPlugin.
 * The BF16/FP32 WMMA kernel below adapts Edge CTA/pipeline strategy,
 * NOT Edge's FP16-MMA / FP16-accumulator kernel with types renamed.
 */
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <cstdint>
#include <string>
#include <vector>
#include <climits>

namespace sensevoice_ffn_edge {
using namespace nvinfer1;
namespace wmma = nvcuda::wmma;

#include "edge_kernel.inc"

class Plugin : public IPluginV3, public IPluginV3OneCore,
               public IPluginV3OneBuild, public IPluginV3OneRuntime {
    int32_t n_, k_, group_;
    std::vector<PluginField> fields_;
    PluginFieldCollection fc_{};
public:
    Plugin(int n, int k, int g) : n_(n),k_(k),group_(g) {}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t==PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t==PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        if (t==PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { try { return new Plugin(n_,k_,group_); } catch (...) { return nullptr; } }
    char const* getPluginName() const noexcept override { return "SenseVoiceFfnW4BF16Gemm"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* o,int32_t no,DataType const* in,int32_t ni) const noexcept override {
        if(no!=1 || ni!=3 || in[0]!=DataType::kBF16 || in[1]!=DataType::kINT8 || in[2]!=DataType::kBF16) return -1;
        o[0]=DataType::kBF16; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
                           DimsExprs* out,int32_t no,IExprBuilder& b) noexcept override {
        if(ni!=3 || no!=1 || ns!=0 || in[0].nbDims<2) return -1;
        out[0]=in[0]; out[0].d[in[0].nbDims-1]=b.constant(n_); return 0;
    }
    bool supportsFormatCombination(int32_t pos,DynamicPluginTensorDesc const* io,
                                   int32_t ni,int32_t no) noexcept override {
        if(ni!=3 || no!=1 || pos<0 || pos>=4) return false;
        auto const& d=io[pos].desc;
        if(d.format!=TensorFormat::kLINEAR) return false;
        return d.type==(pos==1 ? DataType::kINT8 : DataType::kBF16);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int32_t ni,
                            DynamicPluginTensorDesc const*,int32_t no) noexcept override {
        if(ni!=3 || no!=1 || group_!=128 ||
           !((k_==512 && n_==2048)||(k_==2048 && n_==512))) return -1;
        auto a=in[0].desc.dims, q=in[1].desc.dims, s=in[2].desc.dims;
        if(a.nbDims<2 || a.d[a.nbDims-1]!=k_ || q.nbDims!=2 ||
           q.d[0]!=k_ || q.d[1]!=n_/2 || s.nbDims!=2 || s.d[0]!=k_/128 || s.d[1]!=n_) return -1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int32_t,
                            DynamicPluginTensorDesc const*,int32_t) const noexcept override { return 0; }
    int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const*,void const* const* inputs,
                    void* const* outputs,void*,cudaStream_t stream) noexcept override {
        int64_t m=1; auto d=in[0].dims;
        for(int i=0;i<d.nbDims-1;++i) m*=d.d[i];
        if(m<=0 || m>INT_MAX || d.d[d.nbDims-1]!=k_) return -1;
        return launch(inputs[0],inputs[1],inputs[2],outputs[0],static_cast<int>(m),n_,k_,stream);
    }
    int32_t onShapeChange(PluginTensorDesc const*,int32_t,PluginTensorDesc const*,int32_t) noexcept override { return 0; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        fields_.clear();
        fields_.emplace_back("gemm_n",&n_,PluginFieldType::kINT32,1);
        fields_.emplace_back("gemm_k",&k_,PluginFieldType::kINT32,1);
        fields_.emplace_back("group_size",&group_,PluginFieldType::kINT32,1);
        fc_.nbFields=fields_.size(); fc_.fields=fields_.data(); return &fc_;
    }
};

class Creator : public IPluginCreatorV3One {
    PluginField fields_[3]{{"gemm_n",nullptr,PluginFieldType::kINT32,1},
                           {"gemm_k",nullptr,PluginFieldType::kINT32,1},
                           {"group_size",nullptr,PluginFieldType::kINT32,1}};
    PluginFieldCollection fc_{3,fields_};
public:
    char const* getPluginName() const noexcept override { return "SenseVoiceFfnW4BF16Gemm"; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* fc,TensorRTPhase) noexcept override {
        try {
            int n=0,k=0,g=0;
            if(!fc) return nullptr;
            for(int i=0;i<fc->nbFields;++i) {
                auto const& f=fc->fields[i];
                if(f.type!=PluginFieldType::kINT32 || f.length!=1 || !f.data) return nullptr;
                std::string name(f.name); int v=*static_cast<int const*>(f.data);
                if(name=="gemm_n") n=v; else if(name=="gemm_k") k=v; else if(name=="group_size") g=v;
            }
            if(g!=128 || !((k==512 && n==2048)||(k==2048 && n==512))) return nullptr;
            return new Plugin(n,k,g);
        } catch(...) { return nullptr; }
    }
};
REGISTER_TENSORRT_PLUGIN(Creator);
} // namespace sensevoice_ffn_edge

// Direct kernel entry for an independent pre-engine numerical test.
extern "C" int ffn_w4bf16_launch(const void* a,const void* q,const void* s,void* c,
                                int m,int n,int k,void* stream) {
    return sensevoice_ffn_edge::launch(a,q,s,c,m,n,k,static_cast<cudaStream_t>(stream));
}

extern "C" int edge_variant_launch(const void* a,const void* q,const void* s,void* c,int m,int n,int k,void* stream,int variant) {
    auto st=static_cast<cudaStream_t>(stream);
    if(variant==0) return sensevoice_ffn_edge::launch_variant<128,4>(a,q,s,c,m,n,k,st);
    if(variant==1) return sensevoice_ffn_edge::launch_variant<64,4>(a,q,s,c,m,n,k,st);
    if(variant==2) return sensevoice_ffn_edge::launch_variant<128,1>(a,q,s,c,m,n,k,st);
    return 1;
}
