// Read-only TensorRT engine profile inspection; does not create execution contexts.
#include <NvInfer.h>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <vector>
class Logger : public nvinfer1::ILogger {
    void log(Severity s, char const* m) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << m << '\n';
    }
};
static void dims(nvinfer1::Dims d) {
    std::cout << '[';
    for (int i=0;i<d.nbDims;++i) { if(i) std::cout << ','; std::cout << d.d[i]; }
    std::cout << ']';
}
int main(int argc,char** argv) {
    if(argc!=3) { std::cerr << "Usage: inspect_engine ENGINE PLUGIN\n"; return 2; }
    void* plugin=dlopen(argv[2],RTLD_NOW|RTLD_GLOBAL);
    if(!plugin) { std::cerr << dlerror() << '\n'; return 2; }
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    std::ifstream file(argv[1],std::ios::binary);
    if(!file) return 2;
    std::vector<char> data((std::istreambuf_iterator<char>(file)),{});
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(data.data(),data.size()));
    if(!engine) return 1;
    std::cout << "profiles=" << engine->getNbOptimizationProfiles() << " io=" << engine->getNbIOTensors() << '\n';
    for(int i=0;i<engine->getNbIOTensors();++i) {
        auto name=engine->getIOTensorName(i);
        // Static external weights and repeated layer KV tensors have identical profiles.
        std::string n(name);
        if(n!="inputs_embeds" && n!="last_token_ids" && n!="logits" && n!="context_lengths"
           && n!="kvcache_start_index" && n!="past_key_values_0" && n!="present_key_values_0") continue;
        std::cout << name << " shape="; dims(engine->getTensorShape(name)); std::cout << '\n';
        if(engine->getTensorIOMode(name)!=nvinfer1::TensorIOMode::kINPUT) continue;
        for(int p=0;p<engine->getNbOptimizationProfiles();++p) {
            std::cout << " profile=" << p;
            for(auto s:{nvinfer1::OptProfileSelector::kMIN,nvinfer1::OptProfileSelector::kOPT,nvinfer1::OptProfileSelector::kMAX}) {
                std::cout << ' '; dims(engine->getProfileShape(name,p,s));
            }
            std::cout << '\n';
        }
    }
}
