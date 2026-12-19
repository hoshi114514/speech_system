#pragma once
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace sensevoice {
class Args {
 std::map<std::string,std::string> values_;
 public:
 std::vector<std::string> plugins;
 Args(int argc,char**argv,const std::vector<std::string>& allowed){
  for(int i=1;i<argc;++i){std::string k=argv[i];bool ok=false;for(const auto& a:allowed)if(k==a)ok=true;
   if(!ok || i+1==argc)throw std::runtime_error("Unknown option or missing value: "+k);
   std::string v=argv[++i];if(k=="--plugin")plugins.push_back(v);else if(!values_.emplace(k,v).second)throw std::runtime_error("Duplicate option: "+k);
  }
 }
 bool Has(const std::string& k)const{return values_.count(k);}
 std::string Get(const std::string&k,const std::string& fallback="")const{auto i=values_.find(k);return i==values_.end()?fallback:i->second;}
 std::string Need(const std::string&k)const{auto v=Get(k);if(v.empty())throw std::runtime_error("Required option: "+k);return v;}
 int Integer(const std::string&k,int fallback)const{if(!Has(k))return fallback;auto s=Get(k);size_t end=0;int v=std::stoi(s,&end);if(end!=s.size())throw std::runtime_error("Invalid integer: "+k);return v;}
 float Float(const std::string&k,float fallback)const{if(!Has(k))return fallback;auto s=Get(k);size_t end=0;float v=std::stof(s,&end);if(end!=s.size())throw std::runtime_error("Invalid number: "+k);return v;}
};
}
