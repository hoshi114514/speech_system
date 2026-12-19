#include "sensevoice/trt_common.h"
#include "sensevoice/args.h"
#include <NvOnnxParser.h>
#include <nlohmann/json.hpp>
using namespace sensevoice;
int main(int argc,char**argv){try{
 if(argc==1){std::cerr<<"sensevoice-build --onnx MODEL --engine PLAN [--plugin LIB] [--fp16 0|1] [--min-frames 1 --opt-frames 128 --max-frames 512] [--workspace-mib 4096] [--metadata FILE]\n";return 2;}
 Args a(argc,argv,{"--onnx","--engine","--plugin","--fp16","--min-frames","--opt-frames","--max-frames","--workspace-mib","--metadata"});
 Logger log;LoadPlugins(a.plugins);InitBuiltinPlugins(log);
 int lo=a.Integer("--min-frames",1),opt=a.Integer("--opt-frames",128),hi=a.Integer("--max-frames",512);
 int workspace=a.Integer("--workspace-mib",4096),fp16=a.Integer("--fp16",1);
 Require(lo>=1 && lo<=opt && opt<=hi && hi<=8192,"Invalid speech optimization profile");
 Require(workspace>=1 && workspace<=65536 && (fp16==0 || fp16==1),"Invalid workspace/fp16 option");
 std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(log));Require(bool(builder),"Cannot create builder");
 std::unique_ptr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(0));Require(bool(net),"Cannot create network");
 std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net,log));Require(bool(parser),"Cannot create ONNX parser");
 Require(parser->parseFromFile(a.Need("--onnx").c_str(),int(nvinfer1::ILogger::Severity::kINFO)),"ONNX parse failed");
 Require(net->getNbInputs()==4,"Expected exactly speech, speech_lengths, language, textnorm inputs");
 bool speech=false;std::vector<std::string> small;
 for(int i=0;i<net->getNbInputs();++i){auto* t=net->getInput(i);std::string name=t->getName();auto d=t->getDimensions();
  if(name=="speech"){Require(t->getType()==nvinfer1::DataType::kFLOAT && d.nbDims==3 && d.d[0]==1 && d.d[1]==-1 && d.d[2]==560,"speech must be FP32 [1,-1,560]");speech=true;}
  else {Require(name=="speech_lengths" || name=="language" || name=="textnorm","Unexpected ONNX input: "+name);Require(t->getType()==nvinfer1::DataType::kINT32 && d.nbDims==1 && d.d[0]==1,"Control input must be INT32 [1]: "+name);small.push_back(name);}
 }
 Require(speech && small.size()==3,"Missing required inputs");
 std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());Require(bool(config),"Cannot create builder config");
 config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,size_t(workspace)*1024*1024);
 config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
 if(fp16)config->setFlag(nvinfer1::BuilderFlag::kFP16);
 auto* profile=builder->createOptimizationProfile();Require(profile!=nullptr,"Cannot create optimization profile");
 for(auto v:{std::pair{nvinfer1::OptProfileSelector::kMIN,lo},std::pair{nvinfer1::OptProfileSelector::kOPT,opt},std::pair{nvinfer1::OptProfileSelector::kMAX,hi}})
  Require(profile->setDimensions("speech",v.first,nvinfer1::Dims3(1,v.second,560)),"Cannot set speech profile");
 Require(profile->isValid() && config->addOptimizationProfile(profile)>=0,"Invalid optimization profile");
 std::cerr<<"Building TensorRT "<<NV_TENSORRT_MAJOR<<'.'<<NV_TENSORRT_MINOR<<" FP16="<<fp16<<" profile="<<lo<<'/'<<opt<<'/'<<hi<<'\n';
 std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*net,*config));Require(bool(plan),"TensorRT build failed");
 auto path=a.Need("--engine");std::ofstream out(path,std::ios::binary);Require(bool(out.write(static_cast<const char*>(plan->data()),plan->size())),"Engine write failed");out.close();Require(bool(out),"Engine close failed");
 std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(log));Require(bool(runtime),"Cannot create runtime");
 std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(plan->data(),plan->size()));Require(bool(engine),"Cannot inspect built engine");
 std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());Require(bool(inspector),"Cannot create inspector");
 nlohmann::json meta={{"schema_version",1},{"onnx",a.Need("--onnx")},{"engine",path},{"tensorrt_version",std::to_string(NV_TENSORRT_MAJOR)+"."+std::to_string(NV_TENSORRT_MINOR)+"."+std::to_string(NV_TENSORRT_PATCH)},{"fp16_requested",bool(fp16)},{"speech_profile",{lo,opt,hi}},{"plugins",a.plugins}};
 cudaDeviceProp prop{};int device=0;CheckCuda(cudaGetDevice(&device));CheckCuda(cudaGetDeviceProperties(&prop,device));meta["device"]={{"name",prop.name},{"sm",prop.major*10+prop.minor}};
 for(int i=0;i<engine->getNbIOTensors();++i){const char* n=engine->getIOTensorName(i);auto d=engine->getTensorShape(n);std::vector<int64_t> dims(d.d,d.d+d.nbDims);meta["tensors"].push_back({{"name",n},{"dtype",Dtype(engine->getTensorDataType(n))},{"shape",dims},{"input",engine->getTensorIOMode(n)==nvinfer1::TensorIOMode::kINPUT}});}
 auto info=inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);if(info){auto parsed=nlohmann::json::parse(info,nullptr,false);meta["inspector"]=parsed.is_discarded()?nlohmann::json(info):parsed;}
 std::ofstream mf(a.Get("--metadata",path+".json"));Require(bool(mf<<meta.dump(2)<<'\n'),"Metadata write failed");
 return 0;
 }catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}
