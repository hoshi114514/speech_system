// Experimental bounded linear draft verification, app-owned (no SDK changes).
#include "runtime/llmInferenceRuntime.h"
#include "runtime/streaming.h"
#include "tokenizer/tokenizer.h"
#include "common/checkMacros.h"
#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <chrono>
#include <cmath>

namespace trt_edgellm { namespace rt {
namespace {
constexpr int32_t kMaxDraftTokens = 100;

int32_t draftLimit()
{
    auto const* env = std::getenv("QWEN_MAX_DRAFT_TOKENS");
    if (!env) return kMaxDraftTokens;
    int32_t limit = 0;
    for (; *env; ++env)
    {
        check::check(*env >= '0' && *env <= '9', "QWEN_MAX_DRAFT_TOKENS must be an integer in [1, 100]");
        limit = limit * 10 + (*env - '0');
        check::check(limit <= kMaxDraftTokens, "QWEN_MAX_DRAFT_TOKENS exceeds 100");
    }
    check::check(limit > 0, "QWEN_MAX_DRAFT_TOKENS must be positive");
    return limit;
}

void checkDraftProfile(nvinfer1::Dims const& shape, int32_t limit)
{
    check::check(shape.nbDims == 2 && shape.d[1] >= limit + 1,
        "Insufficient last_token_ids prefill profile for configured QWEN_MAX_DRAFT_TOKENS; rebuild verification engine");
}
} // namespace

LLMInferenceRuntime::ChoiceScores LLMInferenceRuntime::scoreChoices(
    LLMGenerationRequest const& request, std::vector<std::string> const& choices,
    bool diagnosticFullLogits, cudaStream_t stream, LLMGenerationRequest const* rollbackRequest)
{
    check::check(request.requests.size()==1 && !hasDraftModel() && !mVisionRunner && !mAudioRunner
        && !mActionRunner && mDeployment.base.numLinearAttnLayers==0 && !mDeployment.base.useTrtNativeOps
        && mDeployment.base.maxSupportedLoraRank==0, "Choice scoring supports vanilla plugin text only");
    check::check(request.streamChannels.empty() && !request.onTokenGenerated.has_value()
        && request.requests[0].imageBuffers.empty() && request.requests[0].audioBuffers.empty()
        && !request.requests[0].pastTrajectory.has_value() && request.requests[0].stopStrings.empty(),
        "Choice scoring accepts text without streams/callbacks/stops");
    for(auto const& message:request.requests[0].messages)
        for(auto const& content:message.contents)
            check::check(content.type=="text", "Choice scoring accepts only text");
    check::check(!choices.empty() && choices.size()<=16, "Expected 1..16 choices");
    auto const start=std::chrono::steady_clock::now();
    ChoiceScores result;
    LLMGenerationRequest::FormattedRequest formatted;
    check::check(mTokenizer->applyChatTemplate(request.requests[0],formatted,request.applyChatTemplate,
        request.addGenerationPrompt,request.enableThinking), "Choice chat template failed");
    result.formattedPrompt=formatted.formattedCompleteRequest;
    result.promptIds=mTokenizer->encode(result.formattedPrompt,false);
    int32_t const p=result.promptIds.size(), v=mDeployment.base.outputVocabSize;
    check::check(p>=2 && p<=mDeployment.base.maxSupportedInputLength
        && p<=mDeployment.base.maxKVCacheCapacity,"Choice prompt exceeds input/KV limits");
    std::vector<int32_t> mapping(v);
    std::iota(mapping.begin(),mapping.end(),0);
    if(mDeployment.base.reducedVocabSize>0)
    {
        CUDA_CHECK(cudaMemcpyAsync(mapping.data(),mBaseVocabMappingTable.rawPointer(),v*sizeof(int32_t),
            cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    for(auto const& choice:choices)
    {
        auto appended=mTokenizer->encode(result.formattedPrompt+choice,false);
        check::check(appended.size()==result.promptIds.size()+1
            && std::equal(result.promptIds.begin(),result.promptIds.end(),appended.begin()),
            "Choice must be exactly one token at the actual template answer position");
        auto id=appended.back();
        auto index=std::find(mapping.begin(),mapping.end(),id);
        check::check(index!=mapping.end(),"Choice absent from reduced output vocabulary");
        result.choiceIds.push_back(id);result.outputIndices.push_back(index-mapping.begin());
    }
    int32_t reuse=0, rollback=0;
    if(rollbackRequest)
    {
        check::check(rollbackRequest->requests.size()==1, "Expected one rollback request");
        LLMGenerationRequest::FormattedRequest base;
        check::check(mTokenizer->applyChatTemplate(rollbackRequest->requests[0],base,
            rollbackRequest->applyChatTemplate,rollbackRequest->addGenerationPrompt,rollbackRequest->enableThinking),
            "Rollback template failed");
        auto baseIds=mTokenizer->encode(base.formattedCompleteRequest,false);
        while(rollback<std::min<int32_t>(baseIds.size(),p) && baseIds[rollback]==result.promptIds[rollback]) ++rollback;
        check::check(rollback>0, "Branch and rollback request have no common prefix");
        if(mActiveCacheEnabled && mActiveLoraName.empty())
        {
            int32_t limit=std::min<int32_t>(mActiveTokenIds.size(),p-2);
            while(reuse<limit && mActiveTokenIds[reuse]==result.promptIds[reuse]) ++reuse;
        }
    }
    // Raw score_choices remains deliberately cold. A branch reuses actual written
    // token metadata, but ALWAYS revokes prior prepared state before any KV write.
    invalidateActiveCache();
    auto& cache=*mSharedResources->cacheManagers[0];
    check::check(mHostReuseKVCacheLengths.reshape({1}),"reshape");
    mHostReuseKVCacheLengths.dataPointer<int32_t>()[0]=reuse;
    cache.resetForNewSequences(mHostReuseKVCacheLengths,stream);
    int32_t const suffix=p-reuse;
    check::check(mIdsInput.reshape({1,suffix}) && mPipelineIO->inputsEmbeds.reshape({1,suffix,mDeployment.base.hiddenSize})
        && mPipelineIO->hostContextLengths.reshape({1}) && mPipelineIO->outputLogits.reshape({1,v}),"reshape");
    CUDA_CHECK(cudaMemcpyAsync(mIdsInput.rawPointer(),result.promptIds.data()+reuse,suffix*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
    mEmbeddingPre->embed(mIdsInput,std::nullopt,std::nullopt,*mPipelineIO,stream);
    mPipelineIO->hostContextLengths.dataPointer<int32_t>()[0]=suffix;
    // Existing step preparer selects suffix-1. Ordinary engine selectLen=1 suffices.
    mStepPreparer->prepare(InferencePhase::kPrefill,1,cache,*mPipelineIO,stream);
    auto dims=mDeployment.base.prefillDims(1,suffix,reuse==0);
    check::check(mBaseExecutor->prepare(0,dims,mBaseTensorMap,stream) && mBaseExecutor->execute(stream),
        "Choice scoring prefill failed"); // Exactly ONE engine execution; never invoke decoder/sampler.
    result.scores.resize(choices.size());
    for(size_t i=0;i<choices.size();++i)
        CUDA_CHECK(cudaMemcpyAsync(&result.scores[i],mPipelineIO->outputLogits.dataPointer<float>()+result.outputIndices[i],
            sizeof(float),cudaMemcpyDeviceToHost,stream));
    if(diagnosticFullLogits || rollbackRequest)
    {
        result.fullLogits.resize(v);
        CUDA_CHECK(cudaMemcpyAsync(result.fullLogits.data(),mPipelineIO->outputLogits.rawPointer(),v*sizeof(float),
            cudaMemcpyDeviceToHost,stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if(rollbackRequest)
    {
        double const maximum=*std::max_element(result.fullLogits.begin(),result.fullLogits.end());
        double denominator=0;
        for(auto value:result.fullLogits) denominator+=std::exp(double(value)-maximum);
        for(auto index:result.outputIndices)
        {
            double probability=std::exp(double(result.fullLogits[index])-maximum)/denominator;
            result.outputProbabilities.push_back(probability); result.labelMass+=probability;
            int32_t rank=1;
            for(int32_t j=0;j<v;++j)
                if(result.fullLogits[j]>result.fullLogits[index]
                    || (result.fullLogits[j]==result.fullLogits[index] && j<index)) ++rank;
            result.outputRanks.push_back(rank);
        }
        if(!diagnosticFullLogits) result.fullLogits.clear();
    }
    mLastPrefillTokens={reuse,suffix};
    result.reusedInputTokens=reuse; result.computedInputTokens=suffix;
    if(rollbackRequest)
    {
        // Every prompt token was written, no sampled token exists. Drop branch KV
        // logically to the exact base-template LCP; stale suffix slots get overwritten.
        mHostReuseKVCacheLengths.dataPointer<int32_t>()[0]=rollback;
        cache.resetForNewSequences(mHostReuseKVCacheLengths,stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if(mActiveCacheEnabled)
        {
            mActiveTokenIds.assign(result.promptIds.begin(),result.promptIds.begin()+rollback);
            mActiveLoraName.clear();
        }
        result.rollbackPrefixTokens=rollback;
    }
    result.synchronizedSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return result;
}

LLMInferenceRuntime::DraftVerificationResult LLMInferenceRuntime::verifyDraft(
    LLMGenerationRequest const& request, std::vector<int32_t> const& candidates,
    int32_t acceptTopK, cudaStream_t stream, std::vector<int32_t> const& forcedPrefix,
    bool diagnosticSequential, bool streamOutput, bool pauseAtBudget, bool validationOnly)
{
    check::check(request.requests.size() == 1 && !hasDraftModel() && !mVisionRunner && !mAudioRunner
        && !mActionRunner && mDeployment.base.numLinearAttnLayers == 0 && !mDeployment.base.useTrtNativeOps
        && mDeployment.base.maxSupportedLoraRank == 0, "Verification supports vanilla plugin full-attention text only");
    check::check(request.requests[0].imageBuffers.empty() && request.requests[0].audioBuffers.empty()
        && !request.requests[0].pastTrajectory.has_value(), "Only text input is supported");
    for(auto const& message : request.requests[0].messages)
        for(auto const& content : message.contents)
            check::check(content.type == "text", "Only text message contents are supported");
    check::check(!request.requests[0].messages.empty() && request.streamChannels.size() <= 1
        && !request.onTokenGenerated.has_value() && request.requests[0].stopStrings.empty(),
        "Verification does not support callbacks or stop strings");
    auto cancelled = [&]() { return !request.streamChannels.empty() && request.streamChannels[0]
        && request.streamChannels[0]->isCancelled(); };
    check::check(!cancelled(), "Verification cancelled before prefill");
    auto const limit = draftLimit();
    check::check((!candidates.empty() || ((pauseAtBudget || validationOnly) && candidates.size() == 0))
        && candidates.size() <= static_cast<size_t>(limit)
        && request.maxGenerateLength >= static_cast<int32_t>(candidates.size()),
        "Expected candidate IDs within configured draft and output budgets");
    auto shape = mBaseExecutor->getProfileShape("last_token_ids", 0, nvinfer1::OptProfileSelector::kMAX);
    checkDraftProfile(shape, limit);
    LLMGenerationRequest::FormattedRequest formatted;
    mTokenizer->applyChatTemplate(request.requests[0], formatted, request.applyChatTemplate,
        request.addGenerationPrompt, request.enableThinking);
    auto prompt = mTokenizer->encode(formatted.formattedCompleteRequest, false);
    check::check(forcedPrefix.size() <= static_cast<size_t>(limit), "Diagnostic prefix exceeds configured draft budget");
    prompt.insert(prompt.end(), forcedPrefix.begin(), forcedPrefix.end());
    int32_t const p = prompt.size(), n = candidates.size(), v = mDeployment.base.outputVocabSize;
    check::check(p > 0 && p+n <= mDeployment.base.maxSupportedInputLength
        && p + request.maxGenerateLength <= mDeployment.base.maxKVCacheCapacity,
        "Verification prompt/candidates/output exceed input or KV budget");
    std::vector<int32_t> mapping(v);
    std::iota(mapping.begin(), mapping.end(), 0);
    if (mDeployment.base.reducedVocabSize > 0)
    {
        CUDA_CHECK(cudaMemcpyAsync(mapping.data(), mBaseVocabMappingTable.rawPointer(), v*sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    for (auto id : forcedPrefix)
        check::check(id != mTokenizer->getEosId() && std::find(mapping.begin(),mapping.end(),id)!=mapping.end(),
            "Invalid diagnostic forced-prefix token");
    for (size_t i=0;i<candidates.size();++i)
    {
        check::check(std::find(mapping.begin(), mapping.end(), candidates[i]) != mapping.end(),
            "Candidate ID is outside target output vocabulary");
        check::check(candidates[i] != mTokenizer->getEosId() || i+1 == candidates.size(),
            "EOS must be the last candidate");
    }
    auto const verificationStart=std::chrono::steady_clock::now();
    // Reuse only actually-written prompt tokens, never the prior draft tail.
    // Keep prompt[-1] in the suffix to obtain row0, and at least two suffix
    // tokens to keep the plugin prefill convention distinct from decode Graph.
    int32_t reuse=0;
    if(mActiveCacheEnabled && !diagnosticSequential && forcedPrefix.empty() && mActiveLoraName.empty())
    {
        int32_t limit=std::min<int32_t>(mActiveTokenIds.size(),p-1);
        while(reuse<limit && mActiveTokenIds[reuse]==prompt[reuse]) ++reuse;
        reuse=std::min(reuse,p+n-2);
    }
    ++mActiveLease;
    mActiveTokenIds.clear(); // Failures cannot publish stale KV metadata.
    auto& cache = *mSharedResources->cacheManagers[0];
    check::check(mHostReuseKVCacheLengths.reshape({1}), "reshape");
    mHostReuseKVCacheLengths.dataPointer<int32_t>()[0] = reuse;
    cache.resetForNewSequences(mHostReuseKVCacheLengths, stream);
    // Test-only oracle: actual prompt prefill followed by one-token, teacher-forced
    // decode-profile executions. Never used by the public verification API.
    if(diagnosticSequential)
    {
        std::vector<float> sequential((n+1)*v);
        auto runReference = [&](std::vector<int32_t> const& tokens, bool initial, int row) {
            int length=tokens.size();
            check::check(mIdsInput.reshape({1,length}),"reshape");
            check::check(mPipelineIO->inputsEmbeds.reshape({1,length,mDeployment.base.hiddenSize}),"reshape");
            CUDA_CHECK(cudaMemcpyAsync(mIdsInput.rawPointer(),tokens.data(),length*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
            mEmbeddingPre->embed(mIdsInput,std::nullopt,std::nullopt,*mPipelineIO,stream);
            mPipelineIO->hostContextLengths.dataPointer<int32_t>()[0]=length;
            mStepPreparer->prepare(initial?InferencePhase::kPrefill:InferencePhase::kDecode,1,cache,*mPipelineIO,stream);
            auto referenceDims=initial?mDeployment.base.prefillDims(1,length,true):mDeployment.base.decodeDims(1);
            check::check(mBaseExecutor->prepare(initial?0:1,referenceDims,mBaseTensorMap,stream)
                && mBaseExecutor->execute(stream),"Sequential teacher-forcing failed");
            if(initial) cache.commitSequenceLength(mPipelineIO->contextLengths,stream);
            else cache.commitSequenceLength(1,stream);
            CUDA_CHECK(cudaMemcpyAsync(sequential.data()+row*v,mPipelineIO->outputLogits.rawPointer(),v*sizeof(float),cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };
        runReference(prompt,true,0);
        for(int i=0;i<n;++i) runReference({candidates[i]},false,i+1);
        // Return only oracle logits; no adoption, continuation or history semantics.
        DraftVerificationResult oracle;
        oracle.logits=std::move(sequential); oracle.vocabSize=v; oracle.promptTokens=p;
        oracle.eosId=mTokenizer->getEosId(); oracle.writtenKV=p+n;
        return oracle;
    }
    std::vector<int32_t> input(prompt.begin()+reuse,prompt.end());
    input.insert(input.end(), candidates.begin(), candidates.end());
    int32_t const suffix=p+n-reuse;
    check::check(mIdsInput.reshape({1,suffix}), "reshape");
    check::check(mPipelineIO->inputsEmbeds.reshape({1,suffix,mDeployment.base.hiddenSize}), "reshape");
    CUDA_CHECK(cudaMemcpyAsync(mIdsInput.rawPointer(), input.data(), input.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    mEmbeddingPre->embed(mIdsInput, std::nullopt, std::nullopt, *mPipelineIO, stream);
    check::check(mPipelineIO->hostContextLengths.reshape({1}), "reshape");
    mPipelineIO->hostContextLengths.dataPointer<int32_t>()[0]=suffix;
    mStepPreparer->prepare(InferencePhase::kPrefill, 1, cache, *mPipelineIO, stream);
    Tensor selected({1,n+1}, DeviceType::kGPU, nvinfer1::DataType::kINT64, "PredGen::selected");
    Tensor logits({1,n+1,v}, DeviceType::kGPU, nvinfer1::DataType::kFLOAT, "PredGen::logits");
    std::vector<int64_t> positions(n+1);
    // row 0 predicts candidate 0 at prompt[-1]; row n predicts the bonus.
    std::iota(positions.begin(), positions.end(), p-reuse-1);
    CUDA_CHECK(cudaMemcpyAsync(selected.rawPointer(), positions.data(), positions.size()*sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    auto map = mBaseTensorMap;
    map.set("last_token_ids",selected);
    map.set("logits",logits);
    auto dims=mDeployment.base.prefillDims(1,suffix,reuse==0);
    dims.selectLen=n+1;
    check::check(mBaseExecutor->prepare(0,dims,map,stream) && mBaseExecutor->execute(stream), "Batched verification prefill failed");
    DraftVerificationResult result;
    result.reusedInputTokens=reuse; result.computedInputTokens=suffix; result.verifiedPositions=n;
    mLastPrefillTokens={reuse,suffix};
    result.promptTokens=p; result.vocabSize=v; result.eosId=mTokenizer->getEosId();
    result.logits.resize((n+1)*v);
    CUDA_CHECK(cudaMemcpyAsync(result.logits.data(),logits.rawPointer(),result.logits.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for(int row=0;row<=n;++row)
    {
        auto begin=result.logits.begin()+row*v;
        auto best=std::max_element(begin,begin+v)-begin;
        result.topIds.push_back(mapping[best]);
        if(row<n)
        {
            int index=std::find(mapping.begin(),mapping.end(),candidates[row])-mapping.begin();
            int rank=1;
            for(int j=0;j<v;++j) if(begin[j]>begin[index] || (begin[j]==begin[index] && j<index)) ++rank;
            result.ranks.push_back(rank);
        }
    }
    for(int i=0;i<n && result.ranks[i]<=acceptTopK;++i)
    {
        result.acceptedIds.push_back(candidates[i]);
        if(candidates[i]==result.eosId) break;
    }
    result.rejectedIndex = static_cast<int32_t>(result.acceptedIds.size()) < n
        ? static_cast<int32_t>(result.acceptedIds.size()) : -1;
    int accepted=result.acceptedIds.size();
    // Discard rejected/suffix KV logically: subsequent decode overwrites these slots.
    // resetForNewSequences installs exact written-prefix start index on device.
    mHostReuseKVCacheLengths.dataPointer<int32_t>()[0]=p+accepted;
    cache.resetForNewSequences(mHostReuseKVCacheLengths,stream);
    result.verificationSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-verificationStart).count();
    auto const continuationStart=std::chrono::steady_clock::now();
    if (validationOnly)
    {
        // Keep the exact prompt + accepted candidate KV as the active reusable
        // prefix for the subsequent prepare refill. Candidate tokens from the
        // rejected suffix never enter this metadata.
        mActiveTokenIds = prompt;
        mActiveTokenIds.insert(mActiveTokenIds.end(), result.acceptedIds.begin(), result.acceptedIds.end());
        mActiveLoraName.clear();
        result.outputIds = result.acceptedIds;
        result.outputText.clear();
        result.acceptedText.clear();
        result.bonusId = result.topIds[accepted];
        result.paused = true;
        result.verifiedOnly = true;
        result.writtenKV = p + accepted;
        result.lease = mActiveLease;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return result;
    }
    DecodingInferenceContext context;
    context.initialize(1,request.maxGenerateLength,std::nullopt,OptionalInputTensors{},"",stream);
    // Legacy requests supply greedy parameters. Strict refill honors the caller's sampling.
    context.temperature=request.temperature; context.topP=request.topP; context.topK=request.topK;
    if(streamOutput)
    {
        check::check(!diagnosticSequential && !request.streamChannels.empty() && request.streamChannels[0],
            "Streaming verification requires a stream channel");
        attachStreamChannel(request.streamChannels[0],0);
        context.slotStreams[0].channel=request.streamChannels[0];
    }
    StreamChannelFinalizer finalizer(context,*mTokenizer);
    auto emit = [&](bool terminal) {
        if(pauseAtBudget) return; // A preparation budget is a pause, not a stream LENGTH event.
        context.finishedStates[0]=terminal?1:0;
        if(terminal)
            context.slotStreams[0].terminalReason=cancelled()?FinishReason::kCancelled:
                (!context.tokenIds[0].empty() && context.tokenIds[0].back()==result.eosId
                    ?FinishReason::kEndId:FinishReason::kLength);
        decodePerSlot(context,*mTokenizer);
        emitChunks(context);
    };
    result.outputIds=result.acceptedIds;
    context.tokenIds[0]=result.outputIds;
    context.currentGenerateLengths[0]=result.outputIds.size();
    bool acceptedTerminal=cancelled() || (!result.outputIds.empty() && result.outputIds.back()==result.eosId)
        || accepted>=request.maxGenerateLength;
    // One incremental decoder state spans accepted prefix and replacement/AR.
    // It holds incomplete UTF-8 bytes rather than exposing U+FFFD at the boundary.
    emit(acceptedTerminal);
    if (!acceptedTerminal)
    {
        result.outputIds.push_back(result.topIds[accepted]);
        context.tokenIds[0]=result.outputIds;
        context.currentGenerateLengths[0]=result.outputIds.size();
        bool terminal=cancelled() || context.tokenIds[0].back()==result.eosId
            || context.currentGenerateLengths[0]>=request.maxGenerateLength;
        emit(terminal);
        auto& strategy=mDecoderRegistry->cachePrimingStrategy();
        while(!terminal)
        {
            if(cancelled()) { emit(true); break; }
            check::check(strategy.decodeStep(context),"Verification continuation failed");
            terminal=cancelled() || context.tokenIds[0].back()==result.eosId
                || context.currentGenerateLengths[0]>=request.maxGenerateLength;
            emit(terminal);
        }
        result.outputIds=context.tokenIds[0];
    }
    // Last sampled AR token is not written; accepted-only length exit is fully written.
    result.writtenKV=p+static_cast<int32_t>(result.outputIds.size())
        -(result.outputIds.size()>result.acceptedIds.size()?1:0);
    result.cancelled=cancelled();
    result.resumable=result.cancelled && result.writtenKV>=p;
    mHostReuseKVCacheLengths.dataPointer<int32_t>()[0]=result.writtenKV;
    cache.resetForNewSequences(mHostReuseKVCacheLengths,stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if(mActiveCacheEnabled)
    {
        mActiveTokenIds=prompt;
        mActiveTokenIds.insert(mActiveTokenIds.end(),result.outputIds.begin(),
            result.outputIds.begin()+(result.writtenKV-p));
        mActiveLoraName="";
    }
    result.paused=pauseAtBudget && !result.cancelled && !result.outputIds.empty()
        && result.outputIds.back()!=result.eosId;
    result.resumable=result.cancelled && result.writtenKV>=p;
    result.lease=mActiveLease;
    result.bonusId=result.topIds[accepted];
    result.continuationSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-continuationStart).count();
    result.acceptedText=mTokenizer->decode(result.acceptedIds,true);
    result.outputText=mTokenizer->decode(result.outputIds,true);
    return result;
}
LLMInferenceRuntime::DraftVerificationResult LLMInferenceRuntime::verifyDraftOnly(
    LLMGenerationRequest const& request, std::vector<int32_t> const& candidates,
    int32_t acceptTopK, cudaStream_t stream)
{
    // Strict three-function API: verification is validation only. The legacy
    // implementation already performs the single multi-position forward and
    // publishes accepted KV, but its continuation section must not run here.
    // Use a zero continuation budget and explicitly suppress stream output;
    // all returned IDs are candidate-derived accepted IDs only.
    check::check(request.maxGenerateLength >= static_cast<int32_t>(candidates.size()),
        "Verification output budget is smaller than candidate");
    auto result = verifyDraft(request, candidates, acceptTopK, stream, {}, false, false, true, true);
    result.outputIds.clear();
    result.outputText.clear();
    result.acceptedText.clear();
    // Keep the state explicitly paused/resumable, while outputIds stays empty
    // so verification never exposes candidate text or a generated continuation.
    result.paused = true;
    result.verifiedOnly = true;
    return result;
}

LLMInferenceRuntime::DraftVerificationResult LLMInferenceRuntime::prepareCandidate(
    LLMGenerationRequest const& request,std::vector<int32_t> const& ids,int32_t topK,cudaStream_t stream)
{
    check::check(mActiveCacheEnabled,"Prepared state requires active cache enabled");
    auto const limit = draftLimit();
    check::check(request.maxGenerateLength >= 1 && request.maxGenerateLength <= limit,
        "Preparation budget exceeds configured draft limit or is nonpositive");
    // Initial preparation uses the same bounded decoder as refill. The empty
    // candidate is valid here: the prompt prefill produces row0/bonus and the
    // decoder advances until budget, EOS, or cooperative cancellation. Returning
    // DraftVerificationResult preserves all sampled IDs and the written KV.
    if (ids.empty())
    {
        return verifyDraft(request, ids, topK, stream, {}, false, false, true, false);
    }
    return verifyDraft(request,ids,topK,stream,{},false,false,true);
}

LLMInferenceRuntime::PreparedTokenOutput LLMInferenceRuntime::outputPreparedTokens(
    DraftVerificationResult& prepared, int32_t maxTokens)
{
    check::check(mActiveCacheEnabled && prepared.lease == mActiveLease &&
        !prepared.outputIds.empty()
        && (prepared.paused || prepared.resumable || prepared.outputIds.back() == prepared.eosId)
        && prepared.writtenKV == static_cast<int32_t>(mActiveTokenIds.size()),
        "Prepared KV lease is stale or not paused/terminal");
    check::check(maxTokens > 0, "Output token count must be positive");
    check::check(prepared.outputTokensEmitted >= 0
        && prepared.outputTokensEmitted <= static_cast<int32_t>(prepared.outputIds.size()),
        "Prepared output cursor is invalid");

    PreparedTokenOutput output;
    int32_t const begin = prepared.outputTokensEmitted;
    int32_t const end = std::min<int32_t>(static_cast<int32_t>(prepared.outputIds.size()), begin + maxTokens);
    if (end > begin)
    {
        output.tokenIds.assign(prepared.outputIds.begin() + begin, prepared.outputIds.begin() + end);
        std::vector<int32_t> prefix(prepared.outputIds.begin(), prepared.outputIds.begin() + end);
        SlotStreamState decoder;
        decoder.sentTokenCount = static_cast<size_t>(begin);
        decoder.pendingBytes = prepared.pendingOutputBytes;
        output.text = tokenizer::emitDelta(decoder, *mTokenizer, prefix, true);
        prepared.outputTokensEmitted = end;
        prepared.pendingOutputBytes = std::move(decoder.pendingBytes);
    }
    output.reachedEos = prepared.outputTokensEmitted > 0
        && prepared.outputIds[prepared.outputTokensEmitted - 1] == prepared.eosId;
    if (output.reachedEos && !prepared.pendingOutputBytes.empty())
    {
        SlotStreamState decoder;
        decoder.pendingBytes = std::move(prepared.pendingOutputBytes);
        output.text.append(tokenizer::emitDeltaFlush(decoder));
        prepared.pendingOutputBytes.clear();
    }
    output.emittedTokens = prepared.outputTokensEmitted - begin;
    output.remainingTokens = static_cast<int32_t>(prepared.outputIds.size()) - prepared.outputTokensEmitted;
    return output;
}

LLMInferenceRuntime::DraftVerificationResult LLMInferenceRuntime::resumePrepared(
    DraftVerificationResult const& prepared,int32_t maxTokens,
    std::shared_ptr<StreamChannel> const& channel,cudaStream_t stream,
    float temperature, float topP, int64_t topK, bool streamOutput, bool pauseAtBudget)
{
    bool const verifiedOnly = prepared.verifiedOnly;
    std::vector<int32_t> const seedIds = verifiedOnly ? prepared.acceptedIds : prepared.outputIds;
    check::check(prepared.lease==mActiveLease
        && (prepared.paused || prepared.resumable || verifiedOnly
            || (!prepared.outputIds.empty() && prepared.outputIds.back()==prepared.eosId))
        && (!seedIds.empty() || verifiedOnly)
        && prepared.writtenKV==static_cast<int32_t>(mActiveTokenIds.size()),
        "Prepared KV lease is stale or not resumable");
    check::check(channel && !channel->isCancelled() && maxTokens>=static_cast<int32_t>(seedIds.size())
        && prepared.promptTokens+maxTokens<=mDeployment.base.maxKVCacheCapacity,"Resume cancelled or exceeds response/KV budget");
    ++mActiveLease; // A resume consumes this lease, even if subsequently cancelled.
    DraftVerificationResult result=prepared;
    result.paused=false;result.lease=mActiveLease;
    result.verifiedOnly=false;
    result.reusedInputTokens=prepared.writtenKV;result.computedInputTokens=0;result.verifiedPositions=0;
    result.verificationSeconds=0;
    auto start=std::chrono::steady_clock::now();
    DecodingInferenceContext context;
    context.initialize(1,maxTokens,std::nullopt,OptionalInputTensors{},"",stream);
    context.temperature=temperature;context.topP=topP;context.topK=topK;
    context.tokenIds[0]=seedIds;context.currentGenerateLengths[0]=seedIds.size();
    context.slotStreams[0].sentTokenCount=static_cast<size_t>(verifiedOnly ? 0 : prepared.outputTokensEmitted);
    context.slotStreams[0].lastEmittedTokenCount=static_cast<size_t>(verifiedOnly ? 0 : prepared.outputTokensEmitted);
    context.slotStreams[0].pendingBytes=prepared.pendingOutputBytes;
    if(streamOutput && !pauseAtBudget)
    {
        check::check(static_cast<bool>(channel), "Streaming resume requires a channel");
        attachStreamChannel(channel,0);context.slotStreams[0].channel=channel;
    }
    StreamChannelFinalizer finalizer(context,*mTokenizer);
    int32_t written=prepared.writtenKV;
    // Ordinary generation evicts the finished slot. Restore its logical length,
    // not its contents: the active lease still owns the same batch-one KV.
    check::check(mHostReuseKVCacheLengths.reshape({1}), "Prepared KV length reshape failed");
    mHostReuseKVCacheLengths.dataPointer<int32_t>()[0] = written;
    mSharedResources->cacheManagers[0]->resetForNewSequences(mHostReuseKVCacheLengths, stream);
    auto emit=[&]() {
        bool terminal=channel->isCancelled()
            || (!context.tokenIds[0].empty() && context.tokenIds[0].back()==prepared.eosId)
            || context.currentGenerateLengths[0]>=maxTokens;
        context.finishedStates[0]=terminal?1:0;
        if(terminal) context.slotStreams[0].terminalReason=channel->isCancelled()?FinishReason::kCancelled:
            (context.tokenIds[0].back()==prepared.eosId?FinishReason::kEndId:FinishReason::kLength);
        if(streamOutput) { decodePerSlot(context,*mTokenizer);emitChunks(context); }
        return terminal;
    };
    bool terminal=emit(); // Release prepared UTF8-safe prefix before any AR GPU work.
    if(!terminal && written==prepared.promptTokens+static_cast<int32_t>(seedIds.size()))
    {
        // All prepared IDs came from accepted/written KV. Saved bonus is the next
        // distribution's greedy sample, not a token requiring another prefill.
        context.tokenIds[0].push_back(prepared.bonusId);++context.currentGenerateLengths[0];
        terminal=emit();
    }
    auto& strategy=mDecoderRegistry->cachePrimingStrategy();
    while(!terminal)
    {
        if(!streamOutput && !terminal)
        {
            check::check(strategy.decodeStep(context), "Prepared draft refill failed");
            ++written;
            terminal = channel->isCancelled() || context.tokenIds[0].back()==prepared.eosId
                || context.currentGenerateLengths[0]>=maxTokens;
            continue;
        }
        if(channel->isCancelled()) { emit();break; }
        check::check(strategy.decodeStep(context),"Prepared AR resume failed");
        ++written;
        terminal=emit();
    }
    result.outputIds=context.tokenIds[0];result.writtenKV=written;
    result.cancelled=streamOutput && channel->isCancelled();
    result.paused=(!streamOutput && !result.outputIds.empty() && result.outputIds.back()!=prepared.eosId)
        || (pauseAtBudget && !result.cancelled && !result.outputIds.empty()
            && result.outputIds.back()!=prepared.eosId);
    result.resumable=result.cancelled && !result.outputIds.empty() && result.writtenKV>=prepared.promptTokens;
    auto prompt=mActiveTokenIds;
    prompt.resize(prepared.promptTokens);
    mActiveTokenIds=std::move(prompt);
    mActiveTokenIds.insert(mActiveTokenIds.end(),result.outputIds.begin(),result.outputIds.begin()+(written-prepared.promptTokens));
    result.outputText=mTokenizer->decode(result.outputIds,true);
    result.continuationSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return result;
}
}}
