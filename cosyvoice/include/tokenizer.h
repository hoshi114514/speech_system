#pragma once
#include "tokenizer/preTokenizer.h"
#include "tokenizer/tokenizerUtils.h"
// CosyVoice uses HF Qwen2 merges.txt, not vocabulary rank as merge rank.
// Reuse the SDK Unicode regex and byte decoding, but preserve actual pair ranks.
struct VoiceTokenizer  {
    std::unique_ptr<trt_edgellm::tokenizer::RegexSplit> split;
    std::unordered_map<std::string,int> vocab;
    std::map<std::pair<std::string,std::string>,int> merges;
    bool loadFromHF(const fs::path&dir) {
        auto j=jsonFile(dir);
        for(auto&e:j.at("model").at("vocab").items())vocab[trt_edgellm::tokenizer::decodeHFTokenToNormal(e.key())]=e.value();
        int rank=0;
        for(auto&m:j.at("model").at("merges")) {
            std::string a,b;
            if(m.is_array()) {
                a=m[0];
                b=m[1];
            }else {
                std::string s=m;
                auto p=s.find(' ');
                require(p!=std::string::npos,"Bad merge");
                a=s.substr(0,p);
                b=s.substr(p+1);
            }
            merges[ {
                trt_edgellm::tokenizer::decodeHFTokenToNormal(a),trt_edgellm::tokenizer::decodeHFTokenToNormal(b)
            }]=rank++;
        }
        auto pattern=j.at("pre_tokenizer").at("pretokenizers")[0].at("pattern").at("Regex").get<std::string>();
        split=std::make_unique<trt_edgellm::tokenizer::RegexSplit>(trt_edgellm::tokenizer::normalizeRegex(pattern));
        return true;
    }
    std::vector<int> encode(const std::string&text,bool=false,bool=false) {
        for(const auto* special:{"<|endoftext|>","<|im_start|>","<|im_end|>"})require(text.find(special)==std::string::npos,"Control/special text tokens forbidden");
        std::vector<int> ids;
        for(auto&piece:split->process(text)) {
            std::vector<std::string> parts;
            for(char b:piece)parts.emplace_back(1,b);
            while(parts.size()>1) {
                int best=INT_MAX;
                std::pair<std::string,std::string> pair;
                for(size_t i=0;i+1<parts.size();i++) {
                    auto it=merges.find( {
                        parts[i],parts[i+1]
                    });
                    if(it!=merges.end()&&it->second<best) {
                        best=it->second;
                        pair=it->first;
                    }
                }
                if(best==INT_MAX)break;
                std::vector<std::string> next;
                for(size_t i=0;i<parts.size();) {
                    if(i+1<parts.size()&&parts[i]==pair.first&&parts[i+1]==pair.second) {
                        next.push_back(parts[i]+parts[i+1]);
                        i+=2;
                    }else next.push_back(parts[i++]);
                }parts.swap(next);
            }
            for(auto&p:parts) {
                auto it=vocab.find(p);
                require(it!=vocab.end(),"Unknown BPE piece");
                ids.push_back(it->second);
            }
        }return ids;
    }
};
