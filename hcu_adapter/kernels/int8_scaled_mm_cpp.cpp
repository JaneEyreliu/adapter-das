// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Framework-free, zero-workspace hipBLASLt token/channel GEMM.
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <unistd.h>

namespace {
struct BlasError : std::runtime_error {
    hipblasStatus_t status;
    explicit BlasError(hipblasStatus_t value)
        : std::runtime_error("hipBLASLt failure"),status(value) {}
};
void check(hipblasStatus_t status) {
    if(status!=HIPBLAS_STATUS_SUCCESS)throw BlasError(status);
}
void hip_check(hipError_t status) {
    if(status!=hipSuccess)throw std::runtime_error("HIP failure");
}
struct Handle {
    hipblasLtHandle_t value=nullptr;

    Handle() {
        check(hipblasLtCreate(&value));
        // Creation queues synchronizer initialization on the legacy stream.
        // A nonblocking capture/replay stream must not race that memset.
        const auto status=hipStreamSynchronize(nullptr);
        if(status!=hipSuccess) {hipblasLtDestroy(value);value=nullptr;hip_check(status);}
    }
    Handle(const Handle&)=delete;
    Handle& operator=(const Handle&)=delete;
    ~Handle() {if(value)hipblasLtDestroy(value);}
};

// HIP user-object destructors cannot call HIP. Return completed graph handles
// to a device-local warm pool instead: hipblasLtDestroy may synchronize the
// whole device, even when this handle's launches have completed. The graph/exec
// retains ownership until HIP invokes the callback. Keep the host pool alive
// through shutdown, when HIP may still invoke callbacks from its own threads.
struct RetiredHandle {int device;Handle* handle;};
struct RetiredHandles {std::mutex mutex;std::vector<RetiredHandle> values;};
RetiredHandles& retired_handles() {static auto* queue=new RetiredHandles;return *queue;}
void retire_graph_handle(void* raw) {
    auto* item=static_cast<RetiredHandle*>(raw);
    auto& queue=retired_handles();
    std::lock_guard<std::mutex> lock(queue.mutex);
    queue.values.push_back(*item);
    delete item;
}
std::unique_ptr<Handle> take_retired_handle(int device) {
    auto& queue=retired_handles();
    std::lock_guard<std::mutex> lock(queue.mutex);
    auto& values=queue.values;
    for(auto entry=values.begin();entry!=values.end();++entry) {
        if(entry->device==device) {
            std::unique_ptr<Handle> result(entry->handle);
            values.erase(entry);
            return result;
        }
    }
    return nullptr;
}
void save_plan(const std::string& filename,const std::string& solution) {
    // Tuning threads may concurrently publish the same geometry. Each writes
    // a fresh inode before atomically replacing the plan in the same directory.
    auto temporary=filename+".XXXXXX";
    const int fd=mkstemp(temporary.data());
    if(fd<0)return;
    auto* output=fdopen(fd,"w");
    if(!output) {
        close(fd);
        std::remove(temporary.c_str());
        return;
    }
    const bool written=std::fputs(solution.c_str(),output)>=0 && std::fputc('\n',output)!=EOF;
    const bool closed=std::fclose(output)==0;
    if(!written || !closed || std::rename(temporary.c_str(),filename.c_str())!=0)
        std::remove(temporary.c_str());
}
struct State {
    hipblasLtHandle_t handle=nullptr;
    hipblasLtMatmulDesc_t desc=nullptr;
    hipblasLtMatmulPreference_t pref=nullptr;
    std::array<hipblasLtMatrixLayout_t,4> layouts{};
    hipblasLtMatmulAlgo_t algo{};
    bool ready=false,rejected=false,tuned=false;
    State(hipblasLtHandle_t context,int m,int n,int k) : handle(context) {
      try {
        check(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32I,HIP_R_32F));
        hipblasOperation_t ta=HIPBLAS_OP_T,tb=HIPBLAS_OP_N;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
        auto mode=HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        auto epilogue=HIPBLASLT_EPILOGUE_DEFAULT;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_EPILOGUE,&epilogue,sizeof(epilogue)));
        check(hipblasLtMatrixLayoutCreate(&layouts[0],HIP_R_8I,k,n,k));
        check(hipblasLtMatrixLayoutCreate(&layouts[1],HIP_R_8I,k,m,k));
        check(hipblasLtMatrixLayoutCreate(&layouts[2],HIP_R_32I,n,m,n));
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
    void run(hipblasLtHandle_t execution_handle,const hipblasLtMatmulAlgo_t& selected,
             const void* a,const void* w,void* out,hipStream_t stream) {
        // This installed INT8 ABI consumes integer alpha/beta even with FP32
        // token/channel scale pointers. C is INT32 and D is BF16, as in LightOp.
        const int32_t alpha=1,beta=0;
        check(hipblasLtMatmul(execution_handle,desc,&alpha,w,layouts[0],a,layouts[1],&beta,
            out,layouts[2],out,layouts[3],&selected,nullptr,0,stream));
    }
    void tune(const void* a,const void* w,void* out,hipStream_t stream,
              const std::string& filename,bool persist) {
        std::array<hipblasLtMatmulHeuristicResult_t,256> choices{};int count=0;
        const auto status=hipblasLtMatmulAlgoGetHeuristic(handle,desc,layouts[0],layouts[1],
            layouts[2],layouts[3],pref,choices.size(),choices.data(),&count);
        if(status==HIPBLAS_STATUS_NOT_SUPPORTED)return;
        check(status);
        if(std::getenv("HCU_INT8_LT_DEBUG"))std::fprintf(stderr,"int8 choices=%d first-state=%d workspace=%zu\n",count,count?choices[0].state:-1,count?choices[0].workspaceSize:0);
        if(count==0 || choices[0].state!=HIPBLAS_STATUS_SUCCESS || choices[0].workspaceSize)return;
        // A saved plan contains only a solution name. Re-admit it through this
        // installed library's current heuristic list; never deserialize an algo.
        std::ifstream saved(filename);
        std::string saved_name;
        if(std::getline(saved,saved_name)) {
            for(int i=0;i<count;++i) {
                auto& candidate=choices[i];
                if(candidate.state==HIPBLAS_STATUS_SUCCESS && !candidate.workspaceSize &&
                   hipblaslt_ext::getSolutionNameFromAlgo(handle,candidate.algo)==saved_name) {
                    algo=candidate.algo;ready=true;tuned=true;return;
                }
            }
        }
        // Inference may create a plan but must never benchmark kernels on a
        // stream participating in distributed execution. Offline tuning is
        // explicitly requested by the caller and persists its selected name.
        if(!persist) {algo=choices[0].algo;ready=true;return;}
        Handle tuning_handle;
        hipEvent_t begin=nullptr,end=nullptr;
        hipStream_t tuning_stream=nullptr;
        try {
            hip_check(hipEventCreate(&begin));hip_check(hipEventCreate(&end));
            hip_check(hipStreamCreateWithFlags(&tuning_stream,hipStreamNonBlocking));
            hip_check(hipEventRecord(begin,stream));
            hip_check(hipStreamWaitEvent(tuning_stream,begin,0));
            auto time=[&](const hipblasLtMatmulAlgo_t& candidate) {
                hipGraph_t graph=nullptr;hipGraphExec_t executable=nullptr;
                bool capturing=false;
                try {
                    hip_check(hipStreamBeginCapture(tuning_stream,hipStreamCaptureModeThreadLocal));
                    capturing=true;
                    for(int i=0;i<16;++i)run(tuning_handle.value,candidate,a,w,out,tuning_stream);
                    auto status=hipStreamEndCapture(tuning_stream,&graph);
                    capturing=false;
                    hip_check(status);
                    hip_check(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
                    for(int i=0;i<3;++i)hip_check(hipGraphLaunch(executable,tuning_stream));
                std::array<float,3> times{};
                for(float& elapsed:times) {
                    hip_check(hipEventRecord(begin,tuning_stream));
                    hip_check(hipGraphLaunch(executable,tuning_stream));
                    hip_check(hipEventRecord(end,tuning_stream));hip_check(hipEventSynchronize(end));
                    hip_check(hipEventElapsedTime(&elapsed,begin,end));
                }
                    std::sort(times.begin(),times.end());
                    hipGraphExecDestroy(executable);hipGraphDestroy(graph);
                    return times[1];
                } catch(...) {
                    if(capturing)hipStreamEndCapture(tuning_stream,&graph);
                    if(executable)hipGraphExecDestroy(executable);
                    if(graph)hipGraphDestroy(graph);
                    throw;
                }
            };
            algo=choices[0].algo;float best=time(algo);const float original=best;
            for(int i=1;i<count;++i) {
                auto& candidate=choices[i];
                if(candidate.state!=HIPBLAS_STATUS_SUCCESS || candidate.workspaceSize)continue;
                const auto name=hipblaslt_ext::getSolutionNameFromAlgo(handle,candidate.algo);
                // Qualify the installed deterministic channelwise family, rather
                // than storing version-specific algorithm indices or one shape.
                if(name.find("Cijk_Alik_Bljk_I8BS_MT")!=0 ||
                   name.find("_bias_channelwise")==std::string::npos ||
                   (name.find("_GSU")!=std::string::npos && name.find("_GSU1_SU0_")==std::string::npos))continue;
                const float elapsed=time(candidate.algo);
                if(elapsed<best*.98f && elapsed<original*.95f) {best=elapsed;algo=candidate.algo;}
            }
            ready=true;tuned=true;
            if(!filename.empty())save_plan(filename,hipblaslt_ext::getSolutionNameFromAlgo(handle,algo));
        } catch(...) {
            if(tuning_stream) {
                (void)hipStreamSynchronize(tuning_stream);
                (void)hipStreamDestroy(tuning_stream);
            }
            if(begin)hipEventDestroy(begin);
            if(end)hipEventDestroy(end);
            throw;
        }
        hipStreamDestroy(tuning_stream);hipEventDestroy(begin);hipEventDestroy(end);
    }
};
// The handle owns a device synchronizer even for zero-workspace algorithms.
// Keep it on one stream; shapes on that stream retain independent descriptors
// and algorithm selection. Descriptors are destroyed before the handle.
struct StreamPlans {
    Handle handle;
    std::map<std::tuple<int,int,int>,std::unique_ptr<State>> shapes;
    // Runtime capture may fork auxiliary streams that eager warmup never uses.
    // Prepare a bounded reserve outside capture for independently owned handles.
    std::vector<std::unique_ptr<Handle>> capture_spares;
    hipEvent_t completed=nullptr;
    unsigned long long last_used=0;
    StreamPlans() {hip_check(hipEventCreateWithFlags(&completed,hipEventDisableTiming));}
    ~StreamPlans() {if(completed)hipEventDestroy(completed);}
};
using StreamKey=std::tuple<int,bool,unsigned long long>;
thread_local std::map<StreamKey,StreamPlans> streams;
constexpr int max_explicit_streams=4;
constexpr int capture_spares_per_stream=4;
// V2 target banks and draft managers retain several multi-stream graphs each.
constexpr int max_capture_handles=128;

// Weak ownership here is essential: thread exit must not destroy a handle
// that a live graph can replay on another thread or stream.
using CaptureKey=std::tuple<int,bool,unsigned long long,StreamKey>;
struct CaptureHandle {
    Handle* handle;
    hipGraph_t last_graph=nullptr;
    unsigned long long last_capture_id=0;
};
thread_local std::map<CaptureKey,std::weak_ptr<CaptureHandle>> captures;

void prune_captures() {
    for(auto entry=captures.begin();entry!=captures.end();) {
        if(entry->second.expired())entry=captures.erase(entry);
        else ++entry;
    }
}
int capture_count(int device) {
    // HIP callbacks can retire graphs without another eager call on this
    // thread. Reclaim only host-side weak records before checking the budget;
    // no HIP resources are allocated or destroyed, including during capture.
    prune_captures();
    int count=0;
    for(const auto& entry:captures)if(std::get<0>(entry.first)==device)++count;
    return count;
}

// The graph keeps a shared host token. The token's deleter only queues the
// HIP resource for later reuse, never calls HIP from a callback.
void release_capture_token(void* raw) {
    delete static_cast<std::shared_ptr<CaptureHandle>*>(raw);
}
void attach_capture_token(hipGraph_t graph,const std::shared_ptr<CaptureHandle>& token) {
    auto* owner=new std::shared_ptr<CaptureHandle>(token);
    hipUserObject_t object=nullptr;
    const auto created=hipUserObjectCreate(&object,owner,release_capture_token,1,
                                          hipUserObjectNoDestructorSync);
    if(created!=hipSuccess) {delete owner;hip_check(created);}
    const auto retained=hipGraphRetainUserObject(graph,object,1,hipGraphUserObjectMove);
    if(retained!=hipSuccess) {(void)hipUserObjectRelease(object,1);hip_check(retained);}
}
auto capture_donor(int device,const StreamKey& stream_id) {
    auto donor=streams.find(stream_id);
    if(donor==streams.end() || donor->second.capture_spares.empty()) {
        donor=streams.lower_bound({device,false,0});
        while(donor!=streams.end() && std::get<0>(donor->first)==device
                && donor->second.capture_spares.empty())++donor;
        if(donor==streams.end() || std::get<0>(donor->first)!=device)return streams.end();
    }
    return donor;
}
Handle* capture_handle(int device,unsigned long long capture_id,hipGraph_t graph,
                       const StreamKey& stream_id,unsigned long long capture_group) {
    const bool shared_group=capture_group!=0;
    const CaptureKey key{device,shared_group,shared_group ? capture_group : capture_id,stream_id};
    auto entry=captures.find(key);
    if(entry!=captures.end()) {
        auto token=entry->second.lock();
        if(token) {
            // Instantiation can destroy the raw graph while its exec retains the
            // token. A new capture may reuse that address: compare capture IDs
            // as well so the new graph also owns the shared handle.
            if(shared_group && (token->last_capture_id!=capture_id || token->last_graph!=graph)) {
                attach_capture_token(graph,token);
                token->last_graph=graph;
                token->last_capture_id=capture_id;
            }
            return token->handle;
        }
        captures.erase(entry);
    }
    if(capture_count(device)>=max_capture_handles)return nullptr;
    auto donor=capture_donor(device,stream_id);
    if(donor==streams.end())return nullptr;
    auto& spare=donor->second.capture_spares.back();
    // Construct host bookkeeping before transferring the spare. On failure,
    // its deleter returns the handle to the warm pool without any HIP calls.
    auto retired=std::make_unique<RetiredHandle>(RetiredHandle{device,nullptr});
    auto value=std::make_unique<CaptureHandle>(CaptureHandle{spare.get(),graph,capture_id});
    auto* item=retired.release();spare.release();donor->second.capture_spares.pop_back();
    auto token=std::shared_ptr<CaptureHandle>(value.release(),
        [item](CaptureHandle* value) {
            item->handle=value->handle;retire_graph_handle(item);delete value;
        });
    attach_capture_token(graph,token);
    captures.emplace(key,token);
    return token->handle;
}

// Graphs own their handles independently. Recycle an eager stream slot only
// after its last submitted GEMM has completed; the stream itself may already
// be destroyed, so query our event rather than a potentially recycled pointer.
thread_local unsigned long long use_sequence=0;
auto admit_explicit_stream(const StreamKey& stream_id) {
    const int device=std::get<0>(stream_id);
    int count=0;
    auto oldest=streams.end();
    for(auto plan=streams.lower_bound({device,true,0});
        plan!=streams.end() && std::get<0>(plan->first)==device;++plan) {
        ++count;
        auto& value=plan->second;
        const auto status=value.last_used ? hipEventQuery(value.completed) : hipSuccess;
        if(status==hipErrorNotReady)continue;
        hip_check(status);
        if(oldest==streams.end() || value.last_used<oldest->second.last_used)oldest=plan;
    }
    if(count<max_explicit_streams)return streams.try_emplace(stream_id).first;
    if(oldest==streams.end())return streams.end();
    // Re-key the completed slot, retaining descriptors, main handle and spare
    // handles. Destroy/recreate here could wait for unrelated busy streams.
    auto slot=streams.extract(oldest);
    slot.key()=stream_id;
    return streams.insert(std::move(slot)).position;
}

StreamKey stream_key(int device,hipStream_t stream) {
    const bool explicit_stream=stream && stream!=hipStreamLegacy && stream!=hipStreamPerThread;
    unsigned long long id=stream==hipStreamPerThread ? 1 : 0;
    // An explicit stream's address can be recycled after it is destroyed.
    if(explicit_stream)hip_check(hipStreamGetId(stream,&id));
    return {device,explicit_stream,id};
}

State* capture_plan(int device,const StreamKey& stream_id,const std::tuple<int,int,int>& key) {
    auto ready=[&](StreamPlans& plans) -> State* {
        auto entry=plans.shapes.find(key);
        return entry!=plans.shapes.end() && entry->second->ready
            && !entry->second->rejected ? entry->second.get() : nullptr;
    };
    auto current=streams.find(stream_id);
    if(current!=streams.end()) {
        if(auto* state=ready(current->second))return state;
    }
    for(auto it=streams.lower_bound({device,false,0});
        it!=streams.end() && std::get<0>(it->first)==device;++it) {
        if(auto* state=ready(it->second))return state;
    }
    return nullptr;
}
}

// Identify the channel scaling order for a fused consumer on this thread.
// 1=vendor, 0=definite fallback, -1=unknown (let the regular call decide).
// Do not create a plan, reserve a graph handle, or enqueue a probe GEMM.
extern "C" int hcu_int8_lt_route(int m,int n,int k,void* raw_stream,
                                  unsigned long long capture_group) {
    try {
        int device;hip_check(hipGetDevice(&device));
        auto stream=static_cast<hipStream_t>(raw_stream);
        hipStreamCaptureStatus status;
        unsigned long long id=0;hipGraph_t graph=nullptr;
        hip_check(hipStreamGetCaptureInfo_v2(stream,&status,&id,&graph));
        const auto sid=stream_key(device,stream);
        const auto key=std::make_tuple(m,n,k);
        if(status==hipStreamCaptureStatusNone) {
            auto plans=streams.find(sid);
            if(plans==streams.end())return -1;
            auto entry=plans->second.shapes.find(key);
            if(entry==plans->second.shapes.end())return -1;
            if(entry->second->rejected)return 0;
            return entry->second->ready ? 1 : -1;
        }
        if(status!=hipStreamCaptureStatusActive)return -1;
        if(!capture_plan(device,sid,key))return 0;
        const auto group=capture_group!=0;
        auto token=captures.find({device,group,group ? capture_group : id,sid});
        if(token!=captures.end() && !token->second.expired())return 1;
        return capture_count(device)<max_capture_handles && capture_donor(device,sid)!=streams.end();
    } catch(...) {return -1;}
}

// 0=fallback without touching output; 1=executed; negative=execution failure.
extern "C" int hcu_int8_lt_run_grouped(int m,int n,int k,const void* a,const void* w,
        const void* sa,const void* sw,void* out,void* raw_stream,
        const char* cache_directory,int allow_tune,unsigned long long capture_group) {
    try {
        int device;hip_check(hipGetDevice(&device));
        auto stream=static_cast<hipStream_t>(raw_stream);
        hipStreamCaptureStatus capture_status;
        unsigned long long capture_id=0;hipGraph_t graph=nullptr;
        hip_check(hipStreamGetCaptureInfo_v2(stream,&capture_status,&capture_id,&graph));
        if(capture_status==hipStreamCaptureStatusInvalidated)return 0;
        const bool capturing=capture_status==hipStreamCaptureStatusActive;
        if(capturing ? allow_tune!=0 : allow_tune==0)return 0;
        if(!capturing)prune_captures();
        const auto stream_id=stream_key(device,stream);
        auto plans=streams.find(stream_id);
        const auto key=std::make_tuple(m,n,k);
        if(capturing) {
            // Warmup can run serially while capture forks auxiliary streams.
            // Reuse host-side descriptors/selection from any warmed stream on
            // this device; each graph/stream still receives its own handle.
            auto* state=capture_plan(device,stream_id,key);
            if(!state)return 0;
            auto* owned=capture_handle(device,capture_id,graph,stream_id,capture_group);
            if(!owned)return 0;
            state->scales(sa,sw);
            state->run(owned->value,state->algo,a,w,out,stream);return 1;
        }
        if(plans==streams.end()) {
            // Keep the default streams available even after exhausting the
            // explicit-stream budget. Cached handles may still be in flight.
            plans=std::get<1>(stream_id) ? admit_explicit_stream(stream_id)
                                       : streams.try_emplace(stream_id).first;
            if(plans==streams.end())return 0;
        }
        auto& cache=plans->second.shapes;
        auto entry=cache.find(key);
        if(entry==cache.end()) {
            entry=cache.emplace(key,std::make_unique<State>(plans->second.handle.value,m,n,k)).first;
        }
        State& state=*entry->second;state.scales(sa,sw);
        if(state.rejected)return 0;
        if(!state.ready || (allow_tune==2 && !state.tuned)) {
            const std::string filename=cache_directory && *cache_directory ?
                std::string(cache_directory)+"/"+std::to_string(m)+"_"+
                std::to_string(n)+"_"+std::to_string(k)+".plan" : "";
            state.tune(a,w,out,stream,filename,allow_tune==2);
            if(!state.ready) {state.rejected=true;return 0;}
        }
        if(allow_tune==1) {
            auto& spares=plans->second.capture_spares;
            while(spares.size()<capture_spares_per_stream
                    && capture_count(device)+spares.size()<max_capture_handles) {
                try {
                    auto spare=take_retired_handle(device);
                    if(!spare)spare=std::make_unique<Handle>();
                    spares.push_back(std::move(spare));
                } catch(const BlasError& error) {
                    // Spare capacity is optional. A recoverable create OOM
                    // must not fail this already-admitted eager GEMM. Keep
                    // partial reserves; other errors remain execution errors.
                    if(error.status!=HIPBLAS_STATUS_ALLOC_FAILED)throw;
                    break;
                }
            }
        }
        state.run(state.handle,state.algo,a,w,out,stream);
        // Only explicit eager streams participate in LRU eviction. Default
        // streams retain their handles, so recording a completion event after
        // every prefill GEMM on them only adds an unnecessary HIP submission.
        if(std::get<1>(stream_id)) {
            hip_check(hipEventRecord(plans->second.completed,stream));
            plans->second.last_used=++use_sequence;
        }
        return 1;
    } catch(...) {return -1;}
}

extern "C" int hcu_int8_lt_run(int m,int n,int k,const void* a,const void* w,
        const void* sa,const void* sw,void* out,void* raw_stream,
        const char* cache_directory,int allow_tune) {
    return hcu_int8_lt_run_grouped(m,n,k,a,w,sa,sw,out,raw_stream,cache_directory,allow_tune,0);
}

extern "C" int hcu_int8_lt_name(int device,int m,int n,int k,char* output,size_t size) {
    try {
        const auto key=std::make_tuple(m,n,k);
        // This legacy query has no stream argument. Search warmed plans on
        // the requested device, starting with the default stream.
        for(auto plans=streams.lower_bound({device,false,0});
            plans!=streams.end() && std::get<0>(plans->first)==device;++plans) {
            const auto& cache=plans->second.shapes;
            auto entry=cache.find(key);
            if(entry==cache.end() || !entry->second->ready)continue;
            State& state=*entry->second;
            auto name=hipblaslt_ext::getSolutionNameFromAlgo(state.handle,state.algo);
            if(name.size()+1>size)return -1;
            std::memcpy(output,name.c_str(),name.size()+1);return 1;
        }
        return 0;
    } catch(...) {return -1;}
}
