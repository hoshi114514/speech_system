#pragma once
#include "support.h"
#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
struct Row { char kind; int id; };
class BistreamSession {
public:
    static constexpr int FILL=6563,EOS=6561;
    static constexpr size_t FIRST_CHUNK_TOKENS=20,NEXT_CHUNK_TOKENS=25,LOOKAHEAD_TOKENS=3;
    Mapped aux;
    VoiceTokenizer tokenizer;
    cudaStream_t stream{};
    void* edge=nullptr;
    Buffer input,output;
    std::vector<Row> pending;
    std::deque<int> textCache,promptSpeech;
    std::vector<int> history,forced,committed;
    std::vector<J> events;
    std::atomic<bool> cancelled{false};
    bool ended=false,done=false,waiting=false;
    int nextFill=15,position=0,calls=0;
    size_t forcedIndex=0;
    std::string bytes;
    std::mt19937 rng{12345};
    std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
    std::function<void(const J&)> sink;
    std::chrono::steady_clock::time_point llmChunkBegun=std::chrono::steady_clock::now();
    size_t llmChunkIndex=0,llmChunkTokens=0;
    bool llmChunkFirst=true;
    BistreamSession(const NativeConfig& cfg):aux(cfg.file("aux_bin"),cfg.file("aux_json")) {
        ck(cudaStreamCreate(&stream));
        require(tokenizer.loadFromHF(cfg.file("tokenizer")),"tokenizer");
        edge=cvCreate(cfg.file("edge_engine").c_str(),cfg.file("edge_config").c_str(),stream);
        require(edge,cvError());output.resize(6564*4);
    }
    ~BistreamSession(){if(edge)cvDestroy(edge);if(stream)cudaStreamDestroy(stream);}
    void event(std::string type,J extra=J::object()) {
        extra["type"]=type;extra["ms"]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        extra["kv"]=position;if(sink)sink(extra);else events.push_back(extra);
    }
    std::vector<J> drain(){auto x=std::move(events);events.clear();return x;}
    void reset(const std::vector<int>&pt={},const std::vector<int>&ps={}) {
        require(cvSessionStart(edge,stream)==0,cvError());
        pending={{'l',0}};textCache.clear();promptSpeech.clear();
        require(!pt.empty()||ps.empty(),"Reference speech requires reference text");
        // Reference-only adaptive interleaving. Every text/speech row is used
        // once, in order; never borrow new user text to complete the reference.
        size_t previous=0;
        for(size_t begin=0;begin<pt.size();begin+=5){
            const size_t end=std::min(begin+5,pt.size());
            const size_t stop=end*ps.size()/pt.size();
            for(size_t i=begin;i<end;i++)pending.push_back({'t',pt[i]});
            for(size_t i=previous;i<stop;i++)pending.push_back({'s',ps[i]});
            previous=stop;
        }
        history.clear();events.clear();committed.clear();bytes.clear();forced.clear();forcedIndex=0;
        rng.seed(12345);nextFill=15;position=0;calls=0;cancelled=false;ended=done=waiting=false;
        start=std::chrono::steady_clock::now();event("reset");
        llmChunkBegun=start;llmChunkIndex=0;llmChunkTokens=0;llmChunkFirst=true;
        if(!pt.empty()||!ps.empty()){
#ifdef PREFIX_UNCACHED
            event("reference_pending",{{"rows",pending.size()},{"cached_before_ready",false}});
#else
            auto t=std::chrono::steady_clock::now();forward();pending.clear();history.clear();
            event("reference_prefill",{{"rows",position},{"compute_ms",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()},{"logits_discarded",true},{"cached_before_ready",true}});
#endif
        }
    }
    void cancel(){cancelled=true; /* No blocked worker: all waiting states return to caller. */}
    void ensureOpen(){require(!ended&&!done&&!cancelled,"Session closed");}
    void appendText(int n){while(n--){pending.push_back({'t',textCache.front()});textCache.pop_front();}}
    std::vector<float> forward() {
        if(cancelled){done=true;event("cancelled");return {};}
        require(!pending.empty(),"Empty pending");
        require(pending.size()<=1024&&pending.size()+position<=2048,"KV/input capacity exceeded; reset required");
        std::vector<__half> rows;
        J trace=J::array();
        for(auto r:pending){std::string name=r.kind=='t'?"llm.model.model.embed_tokens.weight":r.kind=='s'?"speech_embedding.weight":"llm_embedding.weight";
            auto sh=aux.shape(name);require(r.id>=0&&r.id<sh[0],"Embedding ID out of range");
            auto ptr=(const __half*)aux.get(name)+r.id*896;rows.insert(rows.end(),ptr,ptr+896);trace.push_back({std::string(1,r.kind),r.id});}
        input.upload(rows.data(),rows.size()*2,stream);
        require(cvAppendEmbeddings(edge,input.p,pending.size(),output.p,stream)==0,cvError());
        position+=pending.size();calls++;
        event("forward",{{"rows",trace},{"history",history},{"next_fill",nextFill}});
        // DO NOT clear pending: Python keeps lm_input after forward, including on FILL.
        std::vector<float> logits(6564);ck(cudaMemcpyAsync(logits.data(),output.p,6564*4,cudaMemcpyDeviceToHost,stream));ck(cudaStreamSynchronize(stream));
        auto b=(const float*)aux.get("llm_decoder.bias");for(int i=0;i<6564;i++){logits[i]+=b[i];require(std::isfinite(logits[i]),"Nonfinite logits");}double sum=0,sq=0;for(float v:logits){sum+=v;sq+=double(v)*v;}event("logits",{{"sum",sum},{"sum_squares",sq},{"top1",int(std::max_element(logits.begin(),logits.end())-logits.begin())}});return logits;
    }
    int sample(std::vector<float> scores,bool ignore) {
        if(forcedIndex<forced.size())return forced[forcedIndex++];
        if(ignore)scores[EOS]=-INFINITY;
        auto draw=[&](const std::vector<int>&idx){float mx=-INFINITY;for(int i:idx)mx=std::max(mx,scores[i]);std::vector<double>w;for(int i:idx)w.push_back(std::exp(double(scores[i]-mx)));return idx[std::discrete_distribution<int>(w.begin(),w.end())(rng)];};
        std::vector<int>idx(6564);std::iota(idx.begin(),idx.end(),0);
        std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return scores[a]>scores[b];});
        double sum=0;for(int i:idx)sum+=std::exp(double(scores[i]-scores[idx[0]]));
        double cum=0;int n=0;while(n<25&&cum<.8){cum+=std::exp(double(scores[idx[n]]-scores[idx[0]]))/sum;n++;}
        auto top=idx;top.resize(n);int id=draw(top);
        if(std::find(history.begin()+std::max(0,int(history.size())-10),history.end(),id)!=history.end()) {scores[id]=-INFINITY;std::iota(idx.begin(),idx.end(),0);id=draw(idx);}return id;
    }
    void decode(bool final) {
        while(!done&&!cancelled){auto logits=forward();if(logits.empty())break;
            bool force=!final&&int(history.size())==nextFill;
            int id=force?FILL:sample(logits,!final);
            if(force)nextFill+=16;
            if(!final&&id==FILL)nextFill=history.size()+16;
            history.push_back(id);event("selection",{{"id",id},{"forced_fill",force},{"next_fill",nextFill}});
            if(id>=6561){
                if(!final&&id==FILL){
                    if(textCache.size()<5)needMoreText("fill_text_buffer");
                    else waiting=false;
                    return;
                }
                if(final&&id==EOS){done=true;event("eos");return;}
                throw std::runtime_error("Unexpected special token "+std::to_string(id));
            }
            require(id>=0,"Negative speech ID");
            if(llmChunkTokens==0)llmChunkBegun=std::chrono::steady_clock::now();
            ++llmChunkTokens;
            event("speech_token",{{"id",id},{"before_text_end",!ended}});pending={{'s',id}};
            emitLlmChunkTiming(llmChunkFirst?FIRST_CHUNK_TOKENS:NEXT_CHUNK_TOKENS);
        }
        if(cancelled&&!done){done=true;event("cancelled");}
    }
    void needMoreText(const char* reason) {
        // Emit an edge-triggered request.  A producer may send one character or
        // token at a time, so do not turn every partial update into an event.
        if(!waiting){
            event("need_more_text",{{"cached_text_tokens",textCache.size()},
                                      {"required_text_tokens",5},
                                      {"next_fill",nextFill},
                                      {"reason",reason}});
        }
        waiting=true;
    }
    void emitLlmChunkTiming(size_t requiredTokens,bool final=false) {
        if(llmChunkTokens>0&&(final||llmChunkTokens>=requiredTokens)){
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-llmChunkBegun).count();
            event("llm_chunk_timing",{{"chunk_index",llmChunkIndex},{"speech_tokens",llmChunkTokens},{"required_tokens",requiredTokens},{"partial",final&&llmChunkTokens<requiredTokens},{"llm_ms",ms}});
            ++llmChunkIndex;llmChunkTokens=0;llmChunkFirst=false;
        }
    }
    void pushTokens(const std::vector<int>&ids){ensureOpen();if(ids.empty())return;for(int id:ids)require(id>=0&&id<151643,"Text ID out of base vocabulary (special/control IDs forbidden)");
        textCache.insert(textCache.end(),ids.begin(),ids.end());event("text_ids",{{"ids",ids}});
        while(!promptSpeech.empty()&&textCache.size()>=5){appendText(5);for(int n=0;n<15&&!promptSpeech.empty();n++){pending.push_back({'s',promptSpeech.front()});promptSpeech.pop_front();}}
        if(!promptSpeech.empty())return;
        // A network message may contain several text groups. Drain all complete
        // groups now: FILL waits for text, not for another pushTokens() call.
        while(!done&&!cancelled){
            if((!history.empty()&&history.back()==FILL)||(history.empty()&&(pending.empty()||pending.size()==1||position==0))){
                if(textCache.size()<5){needMoreText(history.empty()?"initial_text_buffer":"fill_text_buffer");return;}
                if(!history.empty()&&history.back()==FILL)pending.clear();
                appendText(5);
            }
            waiting=false;decode(false);
            if(done||cancelled)return;
            // decode(false) returns at FILL; iterate even if the queue is empty
            // so the normal waiting state is set consistently.
        }
    }
    // Encode each complete received chunk independently, matching frontend.py.
    // Only an incomplete UTF-8 scalar may wait for a later raw stdin read.
    void pushText(const std::string&delta){ensureOpen();bytes+=delta;
        size_t end=validUTF8(bytes,false);
        auto text=bytes.substr(0,end);bytes.erase(0,end);
        if(!text.empty())pushTokens(tokenizer.encode(text));
    }
    void commit(const std::vector<int>&ids){require(ids.size()>=committed.size()&&std::equal(committed.begin(),committed.end(),ids.begin()),"Tokenizer suffix was unstable; reset required");std::vector<int>newIds(ids.begin()+committed.size(),ids.end());committed=ids;if(!newIds.empty())pushTokens(newIds);}
    static size_t validUTF8(const std::string&s,bool final){size_t i=0;while(i<s.size()){unsigned char c=s[i];int n=c<128?1:c>=194&&c<=223?2:c>=224&&c<=239?3:c>=240&&c<=244?4:0;require(n,"Invalid UTF8 lead");if(i+n>s.size()){require(!final,"Incomplete UTF8 at EOF");return i;}for(int j=1;j<n;j++)require((static_cast<unsigned char>(s[i+j])&192)==128,"Invalid UTF8 continuation");if(n==3){unsigned char d=s[i+1];require(!(c==224&&d<160)&&!(c==237&&d>=160),"Invalid UTF8 scalar");}if(n==4){unsigned char d=s[i+1];require(!(c==240&&d<144)&&!(c==244&&d>=144),"Invalid UTF8 scalar");}i+=n;}return i;}
    void finishText(){ensureOpen();validUTF8(bytes,true);ended=true;event("text_end");
        // Exact Python concat: lm_input (possibly already consumed on FILL), tail, task.
        appendText(textCache.size());pending.push_back({'l',1});decode(true);
        emitLlmChunkTiming(llmChunkFirst?FIRST_CHUNK_TOKENS:NEXT_CHUNK_TOKENS,true);
    }
};
