// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Framework-free, zero-workspace hipBLASLt token/channel GEMM.
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
void check(hipblasStatus_t status) {
    if(status!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("hipBLASLt failure");
}
void hip_check(hipError_t status) {
    if(status!=hipSuccess)throw std::runtime_error("HIP failure");
}
struct Handle {
    hipblasLtHandle_t value=nullptr;

    Handle() {
        const auto created=hipblasLtCreate(&value);
        if(created==HIPBLAS_STATUS_ALLOC_FAILED)throw std::bad_alloc();
        check(created);
        // The vendor initializes the device synchronizer on the legacy stream.
        const auto status=hipStreamSynchronize(nullptr);
        if(status!=hipSuccess) {
            hipblasLtDestroy(value);
            hip_check(status);
        }
    }
    Handle(const Handle&)=delete;
    Handle& operator=(const Handle&)=delete;
    ~Handle() {hipblasLtDestroy(value);}
};
struct State {
    hipblasLtMatmulDesc_t desc=nullptr;
    hipblasLtMatmulPreference_t pref=nullptr;
    std::array<hipblasLtMatrixLayout_t,4> layouts{};
    hipblasLtMatmulAlgo_t algo{};
    bool ready=false,rejected=false;
    State(int m,int n,int k) {
      try {
        check(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        hipblasOperation_t ta=HIPBLAS_OP_T,tb=HIPBLAS_OP_N;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
        auto mode=HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        check(hipblasLtMatrixLayoutCreate(&layouts[0],HIP_R_8F_E4M3,k,n,k));
        check(hipblasLtMatrixLayoutCreate(&layouts[1],HIP_R_8F_E4M3,k,m,k));
        check(hipblasLtMatrixLayoutCreate(&layouts[2],HIP_R_16BF,n,m,n));
        check(hipblasLtMatrixLayoutCreate(&layouts[3],HIP_R_16BF,n,m,n));
        check(hipblasLtMatmulPreferenceCreate(&pref));
        size_t workspace=0;
        check(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)));
      } catch(...) {release();throw;}
    }
    ~State() {release();}
    void release() {
        if(pref)hipblasLtMatmulPreferenceDestroy(pref);
        for(auto layout:layouts)if(layout)hipblasLtMatrixLayoutDestroy(layout);
        if(desc)hipblasLtMatmulDescDestroy(desc);
    }
    void scales(const void* sa,const void* sw) {
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sa,sizeof(sa)));
    }
    void run(hipblasLtHandle_t handle,const hipblasLtMatmulAlgo_t& selected,
             const void* a,const void* w,void* out,hipStream_t stream) {
        const float alpha=1,beta=0;
        check(hipblasLtMatmul(handle,desc,&alpha,w,layouts[0],a,layouts[1],&beta,
            out,layouts[2],out,layouts[3],&selected,nullptr,0,stream));
    }
    void tune(hipblasLtHandle_t handle,const void* a,const void* w,void* out,hipStream_t stream) {
        std::array<hipblasLtMatmulHeuristicResult_t,256> choices{};int count=0;
        check(hipblasLtMatmulAlgoGetHeuristic(handle,desc,layouts[0],layouts[1],
            layouts[2],layouts[3],pref,choices.size(),choices.data(),&count));
        if(count==0 || choices[0].state!=HIPBLAS_STATUS_SUCCESS || choices[0].workspaceSize)return;
        hipEvent_t begin=nullptr,end=nullptr;
        try {
            hip_check(hipEventCreate(&begin));
            hip_check(hipEventCreate(&end));
            auto time=[&](const hipblasLtMatmulAlgo_t& candidate) {
                for(int i=0;i<3;++i)run(handle,candidate,a,w,out,stream);
                std::array<float,3> times{};
                for(float& elapsed:times) {
                    hip_check(hipEventRecord(begin,stream));
                    for(int i=0;i<10;++i)run(handle,candidate,a,w,out,stream);
                    hip_check(hipEventRecord(end,stream));hip_check(hipEventSynchronize(end));
                    hip_check(hipEventElapsedTime(&elapsed,begin,end));
                }
                std::sort(times.begin(),times.end());return times[1];
            };
            algo=choices[0].algo;float best=time(algo);const float original=best;
            for(int i=1;i<count;++i) {
                auto& candidate=choices[i];
                if(candidate.state!=HIPBLAS_STATUS_SUCCESS || candidate.workspaceSize)continue;
                const auto name=hipblaslt_ext::getSolutionNameFromAlgo(handle,candidate.algo);
                // Qualify the installed deterministic channelwise family, rather
                // than storing version-specific algorithm indices or one shape.
                if(name.find("Cijk_Alik_Bljk_F8BS_MT")!=0 ||
                   name.find("_bias_channelwise")==std::string::npos ||
                   (name.find("_GSU")!=std::string::npos && name.find("_GSU1_SU0_")==std::string::npos))continue;
                const float elapsed=time(candidate.algo);
                if(elapsed<best*.98f && elapsed<original*.95f) {best=elapsed;algo=candidate.algo;}
            }
            ready=true;
        } catch(...) {
            if(begin)hipEventDestroy(begin);
            if(end)hipEventDestroy(end);
            throw;
        }
        hipEventDestroy(begin);hipEventDestroy(end);
    }
};
// Descriptors and algorithms are host-side and are reused across streams on
// this host thread. Keep the original device/shape admission and tuning cache.
using PlanKey=std::tuple<int,int,int,int>;
thread_local std::map<PlanKey,std::unique_ptr<State>> cache;
constexpr size_t max_cached_shapes=128;

// Zero-workspace GEMMs still use the handle's device synchronizer. An eager
// stream has an independent handle until its last launch has completed.
using StreamKey=std::tuple<int,bool,unsigned long long>;
struct StreamHandle {
    Handle handle;
    hipEvent_t completed=nullptr;
    unsigned long long last_used=0;
    bool recyclable=true;

    explicit StreamHandle(bool explicit_stream) {
        if(explicit_stream) {
            const auto status=hipEventCreateWithFlags(&completed,hipEventDisableTiming);
            if(status==hipErrorOutOfMemory)throw std::bad_alloc();
            hip_check(status);
        }
    }
    ~StreamHandle() {if(completed)hipEventDestroy(completed);}
};
thread_local std::map<StreamKey,std::unique_ptr<StreamHandle>> streams;
thread_local std::map<int,std::vector<std::unique_ptr<StreamHandle>>> stream_reserves;
thread_local unsigned long long use_sequence=0;
constexpr int max_explicit_streams=4;

StreamKey stream_key(int device,hipStream_t stream) {
    const bool explicit_stream=stream && stream!=hipStreamLegacy && stream!=hipStreamPerThread;
    unsigned long long id=stream==hipStreamPerThread ? 1 : 0;
    if(explicit_stream)hip_check(hipStreamGetId(stream,&id));
    return {device,explicit_stream,id};
}

auto admit_stream(const StreamKey& key) {
    const auto [device,explicit_stream,id]=key;
    if(!explicit_stream) {
        // Only the first legacy-stream call can initialize handles. The
        // vendor constructor waits on that stream to initialize its buffer.
        if(id!=0)return streams.end();
        auto owner=streams.try_emplace(key,std::make_unique<StreamHandle>(false)).first;
        try {
            auto& reserve=stream_reserves[device];
            for(int i=0;i<max_explicit_streams;++i) {
                reserve.push_back(std::make_unique<StreamHandle>(true));
            }
        } catch(const std::bad_alloc&) {
            // Keep the primary and any spares already initialized. Explicit
            // calls without an available spare or finished slot use Triton.
        }
        return owner;
    }

    auto reserved=stream_reserves.find(device);
    if(reserved!=stream_reserves.end() && !reserved->second.empty()) {
        auto owner=streams.try_emplace(key).first;
        owner->second=std::move(reserved->second.back());
        reserved->second.pop_back();
        return owner;
    }
    auto oldest=streams.end();
    for(auto entry=streams.lower_bound({device,true,0});
        entry!=streams.end() && std::get<0>(entry->first)==device;++entry) {
        const auto& plans=*entry->second;
        if(!plans.recyclable)continue;
        const auto status=plans.last_used ? hipEventQuery(plans.completed) : hipSuccess;
        if(status==hipErrorNotReady)continue;
        hip_check(status);
        if(oldest==streams.end() || plans.last_used<oldest->second->last_used)oldest=entry;
    }
    if(oldest==streams.end())return oldest;
    // An event remains queryable after its original stream is destroyed.
    auto slot=streams.extract(oldest);
    slot.key()=key;
    return streams.insert(std::move(slot)).position;
}
}

// 0=fallback without touching output; 1=executed; negative=execution failure.
extern "C" int hcu_fp8_lt_run(int m,int n,int k,const void* a,const void* w,
        const void* sa,const void* sw,void* out,void* raw_stream,int allow_tune) {
    // Eager handles must never become part of a graph that can replay elsewhere.
    if(!allow_tune)return 0;
    try {
        int device;hip_check(hipGetDevice(&device));
        auto stream=static_cast<hipStream_t>(raw_stream);
        const PlanKey key{device,m,n,k};
        auto entry=cache.find(key);
        if(entry==cache.end() && cache.size()>=max_cached_shapes)return 0;
        if(entry!=cache.end() && entry->second->rejected)return 0;
        const auto stream_id=stream_key(device,stream);
        auto owner=streams.find(stream_id);
        if(owner==streams.end())owner=admit_stream(stream_id);
        if(owner==streams.end())return 0;
        if(entry==cache.end()) {
            entry=cache.emplace(key,std::make_unique<State>(m,n,k)).first;
        }
        State& state=*entry->second;state.scales(sa,sw);
        auto& slot=*owner->second;
        try {
            if(!state.ready) {
                state.tune(slot.handle.value,a,w,out,stream);
                if(!state.ready) {
                    // No GEMM was enqueued. Keep the previous completion fence.
                    state.rejected=true;
                    return 0;
                }
            }
            state.run(slot.handle.value,state.algo,a,w,out,stream);
            if(slot.completed) {
                hip_check(hipEventRecord(slot.completed,stream));
                slot.last_used=++use_sequence;
                slot.recyclable=true;
            }
        } catch(...) {
            // Tuning or launch may already have enqueued work beyond the
            // previous event. Drain only this stream before permitting reuse.
            if(slot.completed) {
                slot.recyclable=hipStreamSynchronize(stream)==hipSuccess;
                if(slot.recyclable)slot.last_used=0;
            }
            throw;
        }
        return 1;
    } catch(...) {return -1;}
}

extern "C" int hcu_fp8_lt_name(int device,int m,int n,int k,char* output,size_t size) {
    try {
        auto entry=cache.find(PlanKey{device,m,n,k});
        if(entry==cache.end() || !entry->second->ready)return 0;
        auto owner=streams.lower_bound({device,false,0});
        if(owner==streams.end() || std::get<0>(owner->first)!=device)return 0;
        auto name=hipblaslt_ext::getSolutionNameFromAlgo(owner->second->handle.value,entry->second->algo);
        if(name.size()+1>size)return -1;
        std::memcpy(output,name.c_str(),name.size()+1);return 1;
    } catch(...) {return -1;}
}
