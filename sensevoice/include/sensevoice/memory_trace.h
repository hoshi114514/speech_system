#pragma once
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
namespace sensevoice {
// Opt-in diagnostics only: /proc RSS/PSS are not CUDA device allocations.
inline void MemorySnapshot(const char* stage){
 const char* enabled=std::getenv("SENSEVOICE_MEMORY_TRACE");if(!enabled||std::string(enabled)!="1")return;
 std::ifstream roll("/proc/self/smaps_rollup");std::string line;
 std::cerr<<"[memory] stage="<<stage<<'\n';
 while(std::getline(roll,line))if(line.rfind("Rss:",0)==0||line.rfind("Pss:",0)==0||line.rfind("Private_Dirty:",0)==0||line.rfind("Anonymous:",0)==0)std::cerr<<"[memory] "<<line<<'\n';
 std::ifstream maps("/proc/self/smaps");std::map<std::string,long long> groups;std::string group="other";
 while(std::getline(maps,line)){
  if(line.find(" kB")==std::string::npos && line.find('-')!=std::string::npos){
   auto pos=line.find('/');std::string path=pos==std::string::npos?"":line.substr(pos);
   if(!path.empty())group=path;
   else if(line.find("[stack]")!=std::string::npos)group="[stack]";
   else group="[anonymous/heap]";
  }else if(line.rfind("Rss:",0)==0){std::istringstream s(line.substr(4));long long kb=0;s>>kb;groups[group]+=kb;}
 }
 for(const auto& p:groups)if(p.second>=1024)std::cerr<<"[memory-map] "<<p.second<<" kB "<<p.first<<'\n';
}
}
