/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Modified by Hygon Information Technology Co., Ltd. (2026).
// Source: HYGON-AI/sglang-das@10bfb0c23fc30a77ea083233947d1d428a82bb3b,
// python/sglang/kernels/aot/csrc/gemm/int8_gemm_kernel.cu.
// Keep the unpacked HIP quantization, GEMM and scale closure only. Register
// under an Adapter-owned namespace to coexist with installed SGLang wheels.

#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hipblaslt/hipblaslt.h>
#include <map>
#include <memory>
#include <tuple>
#include <climits>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <c10/util/Half.h>
#include <c10/util/BFloat16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <stdint.h>

// Keep the validated HIP scale arithmetic precise without changing flags for other kernels.
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif

namespace dsv41_unpacked {
// SPDX-License-Identifier: Apache-2.0
// Only the three DSV4.1 channelwise INT8 projections use this bridge.
namespace {
void check(hipblasStatus_t s, const char* op) {
  TORCH_CHECK(s == HIPBLAS_STATUS_SUCCESS, "DSV41 INT8 hipBLASLt ", op,
              " failed, status=", static_cast<int>(s));
}
void require_warmup(hipStream_t stream) {
  hipStreamCaptureStatus state;
  TORCH_CHECK(hipStreamIsCapturing(stream, &state) == hipSuccess,
              "Cannot query HIP capture state");
  TORCH_CHECK(state == hipStreamCaptureStatusNone,
              "Warm up the DSV41 hipBLASLt INT8 shape before graph capture");
}
struct Handle {
  hipblasLtHandle_t value = nullptr;
  Handle() { check(hipblasLtCreate(&value), "create"); }
  ~Handle() { if(value) hipblasLtDestroy(value); }
};
hipblasLtHandle_t handle_for(int device, hipStream_t stream) {
  thread_local std::map<int, std::unique_ptr<Handle>> handles;
  auto it = handles.find(device);
  if(it == handles.end()) {
    require_warmup(stream);
    it = handles.emplace(device, std::make_unique<Handle>()).first;
  }
  return it->second->value;
}
struct Plan {
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr,d=nullptr;
  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasLtMatmulAlgo_t algo;
  Plan(hipblasLtHandle_t h, int64_t m,int64_t n,int64_t cols,int64_t k,
       int64_t g,bool group_major,int64_t algo_rank) {
    check(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32I,HIP_R_32I),"descriptor");
    hipblasOperation_t ta=HIPBLAS_OP_T,tb=HIPBLAS_OP_N;
    check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)),"transA");
    check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)),"transB");
    const int64_t ldx=group_major?k:g*k, ldy=group_major?n:g*n;
    check(hipblasLtMatrixLayoutCreate(&a,HIP_R_8I,k,cols,k),"A layout");
    check(hipblasLtMatrixLayoutCreate(&b,HIP_R_8I,k,m,ldx),"B layout");
    check(hipblasLtMatrixLayoutCreate(&c,HIP_R_32I,cols,m,ldy),"C layout");
    check(hipblasLtMatrixLayoutCreate(&d,HIP_R_32I,cols,m,ldy),"D layout");
    if(g>1) {
      int32_t count=static_cast<int32_t>(g);
      int64_t strides[4]={n*k,group_major?m*k:k,group_major?m*n:n,group_major?m*n:n};
      hipblasLtMatrixLayout_t layouts[4]={a,b,c,d};
      for(int i=0;i<4;i++) {
        check(hipblasLtMatrixLayoutSetAttribute(layouts[i],HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&count,sizeof(count)),"batch count");
        check(hipblasLtMatrixLayoutSetAttribute(layouts[i],HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&strides[i],sizeof(int64_t)),"batch stride");
      }
    }
    check(hipblasLtMatmulPreferenceCreate(&pref),"preference");
    uint64_t workspace=0;
    check(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)),"workspace");
    hipblasLtMatmulHeuristicResult_t results[64]{};
    int count=0;
    const auto status=hipblasLtMatmulAlgoGetHeuristic(h,desc,a,b,c,d,pref,64,results,&count);
    TORCH_CHECK(status==HIPBLAS_STATUS_SUCCESS && count>algo_rank && results[algo_rank].state==HIPBLAS_STATUS_SUCCESS && results[algo_rank].workspaceSize==0,
      "No zero-workspace hipBLASLt INT8->INT32 algorithm: M=",m,", N=",cols,", K=",k,", G=",g,
      ", group_major=",group_major,", status=",static_cast<int>(status),", count=",count,
      ". Forced BLASLt mode never falls back to another GEMM.");
    algo=results[algo_rank].algo;
    const char* log=std::getenv("SGLANG_DSV41_INT8_BLASLT_LOG");
    if(log && log[0]=='1') std::cerr<<"[DSV41_BLASLT_INT8] M="<<m<<" N="<<cols<<" K="<<k<<" G="<<g
      <<" group_major="<<group_major<<" algo_rank="<<algo_rank<<" A/B=INT8 C/D=INT32 compute=INT32 workspace=0\n";
  }
  ~Plan() {
    if(a)hipblasLtMatrixLayoutDestroy(a);if(b)hipblasLtMatrixLayoutDestroy(b);
    if(c)hipblasLtMatrixLayoutDestroy(c);if(d)hipblasLtMatrixLayoutDestroy(d);
    if(pref)hipblasLtMatmulPreferenceDestroy(pref);if(desc)hipblasLtMatmulDescDestroy(desc);
  }
};
Plan& plan_for(int device,hipblasLtHandle_t h,hipStream_t stream,int64_t m,int64_t n,
               int64_t cols,int64_t k,int64_t g,bool group_major,int64_t algo_rank) {
  using Key=std::tuple<int,int64_t,int64_t,int64_t,int64_t,int64_t,bool,int64_t>;
  thread_local std::map<Key,std::unique_ptr<Plan>> plans;
  const Key key{device,m,n,cols,k,g,group_major,algo_rank};
  auto it=plans.find(key);
  if(it==plans.end()) {
    require_warmup(stream);
    it=plans.emplace(key,std::make_unique<Plan>(h,m,n,cols,k,g,group_major,algo_rank)).first;
  }
  return *it->second;
}
void gemm_out(const at::Tensor& q,const at::Tensor& w,at::Tensor out,
              int64_t groups,int64_t tile_n,bool group_major,int64_t algo_rank) {
  TORCH_CHECK(q.is_cuda()&&w.is_cuda()&&out.is_cuda()&&q.device()==w.device()&&q.device()==out.device(),"HCU tensors must share a device");
  TORCH_CHECK(q.scalar_type()==at::kChar&&w.scalar_type()==at::kChar&&out.scalar_type()==at::kInt,"Need INT8 A/B and INT32 output");
  TORCH_CHECK(q.dim()==3&&w.dim()==2&&out.dim()==3&&q.is_contiguous()&&w.is_contiguous()&&out.is_contiguous(),"Need contiguous activation/output and row-major weights");
  TORCH_CHECK(groups>0&&tile_n>=0&&algo_rank>=0&&algo_rank<64,"Invalid grouping/tile");
  const auto m=q.size(group_major?1:0),k=q.size(2);
  TORCH_CHECK(q.size(group_major?0:1)==groups&&w.size(1)==k&&w.size(0)%groups==0,"Invalid grouped input dimensions");
  const auto n=w.size(0)/groups;
  TORCH_CHECK(out.size(group_major?0:1)==groups&&out.size(group_major?1:0)==m&&out.size(2)==n,"Invalid output shape");
  TORCH_CHECK(k>0&&n>0&&k%4==0&&m<=INT_MAX&&n<=INT_MAX&&k<=INT_MAX&&groups<=INT_MAX,"Unsupported INT8 matrix dimensions");
  TORCH_CHECK(groups==1||tile_n==0,"Output-channel tiling is only for dense projections");
  if(m==0)return;
  c10::DeviceGuard guard(q.device());
  auto stream=c10::hip::getCurrentHIPStream(q.get_device()).stream();
  auto h=handle_for(q.get_device(),stream);
  const int32_t alpha=1,beta=0;
  const auto* xp=q.data_ptr<int8_t>();const auto* wp=w.data_ptr<int8_t>();
  auto* yp=out.data_ptr<int32_t>();
  const int64_t step=tile_n?tile_n:n;
  for(int64_t start=0;start<n;start+=step) {
    const auto cols=std::min(step,n-start);
    auto& p=plan_for(q.get_device(),h,stream,m,n,cols,k,groups,group_major,algo_rank);
    check(hipblasLtMatmul(h,p.desc,&alpha,wp+start*k,p.a,xp,p.b,&beta,yp+start,p.c,
                         yp+start,p.d,&p.algo,nullptr,0,stream),"matmul");
  }
}
}

}


namespace dsv41_quant {
// SPDX-License-Identifier: Apache-2.0
// HIP activation quantization and INT32 scale epilogue for DSV4.1 projections.
namespace {
__device__ inline float wave_max(float v) {
  for(int delta=warpSize/2;delta;delta>>=1)v=fmaxf(v,__shfl_xor(v,delta));
  return v;
}
template<typename T>
__global__ void quantize_kernel(const T* x,int8_t* q,float* scales,int64_t k) {
  const auto row=static_cast<int64_t>(blockIdx.x);
  float a=0.0f;
  for(int64_t j=threadIdx.x;j<k;j+=blockDim.x)a=fmaxf(a,fabsf(static_cast<float>(x[row*k+j])));
  a=wave_max(a);
  __shared__ float maxima[32];
  if(threadIdx.x%warpSize==0)maxima[threadIdx.x/warpSize]=a;
  __syncthreads();
  a=threadIdx.x<blockDim.x/warpSize?maxima[threadIdx.x]:0.0f;
  a=wave_max(a);
  if(threadIdx.x==0)maxima[0]=fmaxf(a,1.0e-10f);
  __syncthreads();
  const float absmax=maxima[0];
  const float scale=absmax/127.0f;
  const float inverse=127.0f/absmax;
  if(threadIdx.x==0)scales[row]=scale;
  for(int64_t j=threadIdx.x;j<k;j+=blockDim.x) {
    const float v=static_cast<float>(x[row*k+j])*inverse;
    q[row*k+j]=static_cast<int8_t>(static_cast<int32_t>(roundf(v)));
  }
}
template<typename T,int K,int THREADS>
__global__ __launch_bounds__(THREADS) void quantize_fixed_kernel(const T* x,int8_t* q,float* scales) {
  constexpr int CHUNKS=(K+THREADS-1)/THREADS;
  const auto row=static_cast<int64_t>(blockIdx.x);
  float values[CHUNKS];
  float a=0.0f;
#pragma unroll
  for(int i=0;i<CHUNKS;i++) {
    const int j=threadIdx.x+i*THREADS;
    const float v=j<K?static_cast<float>(x[row*K+j]):0.0f;
    values[i]=v;a=fmaxf(a,fabsf(v));
  }
  a=wave_max(a);
  __shared__ float maxima[32];
  if(threadIdx.x%warpSize==0)maxima[threadIdx.x/warpSize]=a;
  __syncthreads();
  a=threadIdx.x<THREADS/warpSize?maxima[threadIdx.x]:0.0f;
  a=wave_max(a);
  if(threadIdx.x==0)maxima[0]=fmaxf(a,1.0e-10f);
  __syncthreads();
  const float absmax=maxima[0];
  if(threadIdx.x==0)scales[row]=absmax/127.0f;
  const float inverse=127.0f/absmax;
#pragma unroll
  for(int i=0;i<CHUNKS;i++) {
    const int j=threadIdx.x+i*THREADS;
    if(j<K)q[row*K+j]=static_cast<int8_t>(static_cast<int32_t>(roundf(values[i]*inverse)));
  }
}
template<typename T>
void launch_quantize(const T* x,int8_t* q,float* scales,int64_t rows,int64_t k,hipStream_t stream) {
  if(k==256) {
    hipLaunchKernelGGL((quantize_fixed_kernel<T,256,256>),dim3(rows),dim3(256),0,stream,x,q,scales);
  } else if(k==4096) {
    hipLaunchKernelGGL((quantize_fixed_kernel<T,4096,512>),dim3(rows),dim3(512),0,stream,x,q,scales);
  } else if(k==5120) {
    hipLaunchKernelGGL((quantize_fixed_kernel<T,5120,512>),dim3(rows),dim3(512),0,stream,x,q,scales);
  } else {
    hipLaunchKernelGGL((quantize_kernel<T>),dim3(rows),dim3(256),0,stream,x,q,scales,k);
  }
}

template<typename T,bool GROUP_MAJOR>
__global__ void scale_kernel(const int32_t* acc,const float* xs,const float* ws,
                             T* out,int64_t count,int64_t m,int64_t g,int64_t n) {
  const auto col=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(col>=n)return;
  for(int64_t group=blockIdx.z;group<g;group+=gridDim.z) {
    for(int64_t token=blockIdx.y;token<m;token+=gridDim.y) {
      const auto row=token*g+group,j=row*n+col;
      const auto source=GROUP_MAJOR?(group*m+token)*n+col:j;
      const float a=static_cast<float>(acc[source]);
      const float v=(a*xs[row])*ws[group*n+col];
      out[j]=static_cast<T>(v);
    }
  }
}
void launch_check(const char* operation) {
  const auto e=hipGetLastError();
  TORCH_CHECK(e==hipSuccess,"DSV41 HIP ",operation," launch failed: ",hipGetErrorString(e));
}
}
void dsv41_blaslt_quantize_out(const at::Tensor& x,at::Tensor q,at::Tensor scales) {
  TORCH_CHECK(x.is_cuda()&&q.is_cuda()&&scales.is_cuda()&&x.device()==q.device()&&x.device()==scales.device(),"Quantization tensors must share an HCU device");
  TORCH_CHECK(x.dim()>=2&&x.is_contiguous()&&q.is_contiguous()&&scales.is_contiguous(),"Quantization requires contiguous tensors");
  TORCH_CHECK(q.scalar_type()==at::kChar&&scales.scalar_type()==at::kFloat&&q.sizes()==x.sizes(),"Need INT8 output and FP32 scales");
  const auto k=x.size(-1);
  TORCH_CHECK(k>0&&scales.numel()==x.numel()/k,"Invalid quantization scale shape");
  const auto rows=x.numel()/k;
  TORCH_CHECK(rows<=2147483647LL,"Too many quantization rows");
  if(!rows)return;
  c10::DeviceGuard guard(x.device());
  auto stream=c10::hip::getCurrentHIPStream(x.get_device()).stream();
  switch(x.scalar_type()) {
    case at::kBFloat16:launch_quantize(x.data_ptr<c10::BFloat16>(),q.data_ptr<int8_t>(),scales.data_ptr<float>(),rows,k,stream);break;
    case at::kHalf:launch_quantize(x.data_ptr<c10::Half>(),q.data_ptr<int8_t>(),scales.data_ptr<float>(),rows,k,stream);break;
    case at::kFloat:launch_quantize(x.data_ptr<float>(),q.data_ptr<int8_t>(),scales.data_ptr<float>(),rows,k,stream);break;
    default:TORCH_CHECK(false,"INT8 quantization supports BF16/FP16/FP32 input only");
  }
  launch_check("quantize");
}
void dsv41_blaslt_scale_out(const at::Tensor& acc,const at::Tensor& xs,const at::Tensor& ws,
                            at::Tensor out,int64_t groups,bool group_major) {
  TORCH_CHECK(acc.is_cuda()&&xs.is_cuda()&&ws.is_cuda()&&out.is_cuda()&&acc.device()==xs.device()&&acc.device()==ws.device()&&acc.device()==out.device(),"Scale tensors must share an HCU device");
  TORCH_CHECK(acc.scalar_type()==at::kInt&&xs.scalar_type()==at::kFloat&&ws.scalar_type()==at::kFloat,"Need INT32 accumulation and FP32 scales");
  TORCH_CHECK(acc.dim()==3&&out.dim()==3&&groups>0&&out.size(1)==groups,"Invalid grouped scale dimensions");
  TORCH_CHECK(acc.is_contiguous()&&xs.is_contiguous()&&ws.is_contiguous()&&out.is_contiguous(),"Scale tensors must be contiguous");
  const auto m=out.size(0),n=out.size(2),count=out.numel();
  TORCH_CHECK(xs.numel()==m*groups&&ws.numel()==groups*n&&acc.numel()==count&&acc.size(group_major?0:1)==groups&&acc.size(group_major?1:0)==m&&acc.size(2)==n,"Scale shapes do not match accumulation");
  if(!count)return;
  c10::DeviceGuard guard(out.device());
  auto stream=c10::hip::getCurrentHIPStream(out.get_device()).stream();
  const dim3 grid((n+255)/256,static_cast<unsigned>(m<65535?m:65535),static_cast<unsigned>(groups<65535?groups:65535));
#define LAUNCH(T) do { if(group_major) { hipLaunchKernelGGL((scale_kernel<T,true>),grid,dim3(256),0,stream,acc.data_ptr<int32_t>(),xs.data_ptr<float>(),ws.data_ptr<float>(),out.data_ptr<T>(),count,m,groups,n); } else { hipLaunchKernelGGL((scale_kernel<T,false>),grid,dim3(256),0,stream,acc.data_ptr<int32_t>(),xs.data_ptr<float>(),ws.data_ptr<float>(),out.data_ptr<T>(),count,m,groups,n); } } while(0)
  switch(out.scalar_type()) {
    case at::kBFloat16:LAUNCH(c10::BFloat16);break;
    case at::kHalf:LAUNCH(c10::Half);break;
    case at::kFloat:LAUNCH(float);break;
    default:TORCH_CHECK(false,"Scale output supports BF16/FP16/FP32 only");
  }
#undef LAUNCH
  launch_check("scale");
}

}

TORCH_LIBRARY_FRAGMENT(hcu_dsv41_int8,m) {
  m.def("dsv41_int8_gemm_out(Tensor q, Tensor w, Tensor(a!) out, int groups, int tile_n, bool group_major, int algo_rank=0) -> ()");
}
TORCH_LIBRARY_IMPL(hcu_dsv41_int8,CUDA,m) {m.impl("dsv41_int8_gemm_out",dsv41_unpacked::gemm_out);}

TORCH_LIBRARY_FRAGMENT(hcu_dsv41_int8,m) {
  m.def("dsv41_int8_quantize_out(Tensor x, Tensor(a!) q, Tensor(b!) scales) -> ()");
  m.def("dsv41_int8_scale_out(Tensor acc, Tensor xs, Tensor ws, Tensor(a!) out, int groups, bool group_major) -> ()");
}
TORCH_LIBRARY_IMPL(hcu_dsv41_int8,CUDA,m) {
  m.impl("dsv41_int8_quantize_out",dsv41_quant::dsv41_blaslt_quantize_out);
  m.impl("dsv41_int8_scale_out",dsv41_quant::dsv41_blaslt_scale_out);
}
