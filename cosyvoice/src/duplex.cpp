#include "session.h"
#include <thread>
#include <mutex>
#include <condition_variable>
#include <csignal>
int main(int argc,char**argv){signal(SIGPIPE,SIG_IGN);int fd=dup(1);dup2(2,1);try{
 require(argc==3,"Usage: duplex CONFIG REPO_ROOT");NativeConfig cfg(argv[1],argv[2]);
 require(dlopen(cfg.plugin().c_str(),RTLD_NOW|RTLD_GLOBAL|RTLD_DEEPBIND),"Edge plugin");
 BistreamSession s(cfg);size_t engineLoads=1;uint64_t generation=0;auto emit=[&](J j){j["generation"]=generation;j["pid"]=getpid();j["engine_loads"]=engineLoads;j["context_creates"]=engineLoads;auto l=j.dump()+"\n";require(write(fd,l.data(),l.size())==ssize_t(l.size()),"LLM output pipe");};
 s.sink=[&](const J&j){
  const auto type=j.at("type").get<std::string>();
  // Speech tokens are forwarded to the acoustic owner.  Coordination events
  // are forwarded to the protocol owner as well; they are not model tokens.
  if(type=="speech_token"||type=="need_more_text"||type=="llm_chunk_timing")emit(j);
 };s.reset();s.forward();
 Mapped voice(cfg.file("voice_bin"),cfg.file("voice_json"));
 auto pt=voice.vec<int>("prompt_text"),ps=voice.vec<int>("prompt_tokens");emit({{"type","global_ready"},{"engine_loads",1},{"warmups",1}});
 std::mutex mu;std::condition_variable cv;std::deque<J> queue;bool eof=false;bool inputFailed=false;
 std::thread receiver([&]{std::string line;try{while(std::getline(std::cin,line)){auto j=J::parse(line);require(j.is_object()&&j.contains("op")&&j["op"].is_string()&&j.contains("generation")&&j["generation"].is_number_unsigned(),"Invalid native command envelope");std::unique_lock<std::mutex> l(mu);if(j.at("op")=="cancel"){s.cancel();queue.clear();}cv.wait(l,[&]{return queue.size()<32;});queue.push_back(j);cv.notify_one();}}catch(const std::exception&e){std::cerr<<"native input fatal: "<<e.what()<<std::endl;inputFailed=true;s.cancel();}std::lock_guard<std::mutex> l(mu);eof=true;std::cerr<<"native stdin lifecycle: "<<(inputFailed?"input failure":"EOF")<<std::endl;cv.notify_all();});
 while(true){J j;{std::unique_lock<std::mutex> l(mu);cv.wait(l,[&]{return eof||!queue.empty();});if(queue.empty())break;j=queue.front();queue.pop_front();cv.notify_all();}if(j.at("op")=="text_delta"||j.at("op")=="token_delta"||j.at("op")=="text_end")emit({{"type","input_credit"}});auto g=j.at("generation").get<uint64_t>();auto op=j.at("op").get<std::string>();
 try{if(op=="session_start"){generation=g;s.reset(pt,ps);emit({{"type","ready"},{"reference_rows",s.position}});continue;}if(g!=generation)continue;
 if(op=="cancel"){s.cancel();emit({{"type","cancelled"}});}else if(op=="text_delta")s.pushText(j.at("text").get<std::string>());else if(op=="token_delta")s.pushTokens(j.at("tokens").get<std::vector<int>>());else if(op=="text_end"){s.finishText();if(!s.cancelled)emit({{"type","done"}});}
 }catch(const std::exception&e){std::cerr<<"native request error: "<<e.what()<<std::endl;s.cancel();emit({{"type","error"},{"message",e.what()}});}}
 receiver.join();return inputFailed?2:0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
