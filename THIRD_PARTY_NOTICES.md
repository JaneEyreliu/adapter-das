# 第三方与外部来源清单（THIRD_PARTY_NOTICES）

> 本文件登记仓库内所有非本仓原创的源码来源（HYGON 开源合规规则
> `hygon-open-source-v1.7` §4 要求）。新增移植/借源代码时同步登记本表；
> 纯 HYGON 原创文件只需文件头 HYGON Copyright + SPDX，不进本表。

## 1. 外部开源项目

### flash-linear-attention（MIT）

- 项目：flash-linear-attention（fla-org），Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
- 仓库：<https://github.com/fla-org/flash-linear-attention>（MIT）
- 引入版本：经 sglang-das fork 固定 commit `364fabf`（见 §2）整体引入；
  文件内 `Adapted from` 链接为上游 main 快照，以其所在 fork commit 为固定锚点
- 本地路径：`hcu_adapter/fla_hcu/{chunk_delta_h,chunk_intra,chunk_intra_token_parallel,cumsum,index,kda,l2norm,op,utils}.py`
- HYGON 修改：包内 import 重写到本适配层包；携带 fork 的 gfx938 修正
  （清单见 `hcu_adapter/fla_hcu/__init__.py`）。原文件内版权与许可声明原样保留。

### Qwen4 推理与工具解析器（Apache-2.0）

- `hcu_adapter/bridges/_sglang/qwen4_reasoning.py` 从 [SGLang Team 的 Qwen4ReasoningDetector](https://github.com/sgl-project/sglang/blob/3529043266d40a137ab6b031a0f20283f031e430/python/sglang/srt/parser/reasoning_parser.py#L630-L713) 提取，改用宿主的基类和结果类型。
- `hcu_adapter/bridges/_sglang/qwen4_tools.py` 沿用 [Qwen 团队 XML 检测器](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/qwen4_detector.py) 的参数解码逻辑，移植了 [SGLang 的增量扫描器和分段输出逻辑](https://github.com/sgl-project/sglang/blob/5a035f770d05384acb2df7b29459a6479859d50f/python/sglang/srt/function_call/qwen4_detector.py#L817-L1044)。适配旧版宿主的返回类型与截断告警，保留工具调用之间和末尾的正文。
- `tests/adapter/test_sglang_qwen4_parsers.py` 的混合输出场景和分块检查参考 [SGLang 的 Qwen4 检测器测试](https://github.com/sgl-project/sglang/blob/5a035f770d05384acb2df7b29459a6479859d50f/test/registered/unit/function_call/test_qwen4_detector.py)。
- 两份源码均适用仓库根目录的 [Apache-2.0 许可证](LICENSE)。

### vLLM（Apache-2.0）

- 项目：vLLM，Copyright contributors to the vLLM project
- 仓库：<https://github.com/vllm-project/vllm>（Apache-2.0）
- 引入版本：`kda.py` 锚定 vLLM commit `0384aa7150c4c9778efca041ffd1beb3ad2bd694`；
  `conv1d_triton.py` 经 sglang-das fork（`364fabf`）引入
- 本地路径：`hcu_adapter/fla_hcu/{kda,conv1d_triton}.py`
- HYGON 修改：随 fla_hcu 包的 import 重写与 gfx938 修正；原 SPDX/版权声明原样保留。

### causal-conv1d（BSD-3-Clause）

- 项目：causal-conv1d，Copyright (c) 2024, Tri Dao
- 仓库：<https://github.com/Dao-AILab/causal-conv1d>（BSD-3-Clause）
- 引入版本：经 vLLM `causal_conv1d.py` / sglang-das fork（`364fabf`）引入
- 本地路径：`hcu_adapter/fla_hcu/conv1d_triton.py`
- HYGON 修改：同上（import 重写、fork 的 HCU 修复）。

## 2. HYGON 内部仓库移植（同集团血缘，非外部第三方）

> 这些来源属 HYGON 团队自有仓库，无外部许可证义务；为满足来源可追溯
> 要求登记固定 commit。

### sgl-kernel AOT 源码（Apache-2.0，逐字引入）

- 项目：sglang（sgl-kernel 子树），Copyright SGLang Team 及原文件内版权方
  （activation.cu 原始来源为 FlashInfer，Apache-2.0）
- 引入版本：上游 v0.5.22 `python/sglang/kernels/aot/{csrc,include}`
- 本地路径：逐字引入仅加 HYGON 出处头（不改动内容）：
  `csrc/elementwise/activation.cu`、
  `include/hip/{hip_act_and_mul.cuh,hip_vec_dtypes.h,hip_math_def.h}`、
  `include/hip/impl/hip_vec_{bf16,fp32,half}_impl.h`；以及
  `include/activation_utils.h`（上游 utils.h 的最小节选：dispatch 宏 +
  hip 头包含，逐字，出处见文件头注释；完整 utils.h 的 FP8 段 gfx942
  门控不兼容 gfx936，不引入）。
  同模式的历史逐字引入一并补登记：`csrc/attention/merge_attn_states.cu`、
  `include/pytorch_extension_utils_rocm.h`；以及 `csrc/kvcacheio/transfer.cu`
  （上游 `python/sglang/kernels/aot/csrc/kvcacheio/transfer.cu` 逐字引入，
  仅指向最小 `WARP_SIZE` 节选 `include/kvcacheio_utils.h`）。
- HYGON 修改：仅文件头加出处注释；构建经 `setup_hip.py -DUSE_ROCM=1`。

### sglang-das fork（Apache-2.0，sglang 衍生）

- 仓库一：<https://github.com/maxiaobetter/sglang-das>，分支
  `main_glm53_flash_feature_cleanup_tx`，commit `364fabf`
- 仓库二：<https://github.com/HYGON-AI/sglang-das>，commit
  `7b91060ae3ef5e112048988da6f4f673cf4b6a89`
- 本地路径与修改：
  - `hcu_adapter/fla_hcu/`（除 `__init__.py`/`_shim.py` 外全部文件）——
    内核逐字移植，仅包内 import 重写；`_shim.py` 垫片与 `__init__.py`
    为本仓原创（已加 HYGON 头）。
  - `hcu_adapter/fla_hcu/fused_sigmoid_gating_recurrent.py`——KDA decode
    recurrent kernel，同上逐字移植。
  - `hcu_adapter/kernels/engram_gate_triton.py`——算术/归约顺序/launch
    geometry 与源一致，接口扩展（见该文件 docstring 与文件头 Modified by）。
  - `hcu_adapter/aiter_moe.py`——按 fork `fused_experts_impl_aiter` 配方
    重实现的桥接层（非逐字拷贝）。

### SGLang-DAS DSV4.1 unpacked INT8 projection（Apache-2.0）

- 来源：[HYGON-AI/sglang-das@10bfb0c23f](https://github.com/HYGON-AI/sglang-das/blob/10bfb0c23fc30a77ea083233947d1d428a82bb3b/python/sglang/kernels/aot/csrc/gemm/int8_gemm_kernel.cu)，文件最后修改提交 `806b89bf85b9dd5ca37e4515f0415fbac9351e3d`。
- 本地文件 `csrc/gemm/dsv41_int8_hip.cu` 保留原 SGLang Team 版权与 Apache-2.0 声明。
- 提取 unpacked HIP 的 quantize、INT8→INT32 GEMM、scale 闭包和原 schema。注册域改为 `hcu_dsv41_int8`，由 `setup_hip.py` 编入常规 HIP wheel。量化保留 `1e-10` absmax 下界及 `roundf` 半整数向远离零舍入，对 vLLM 原生量化存在已知差异。

### lmslim（HYGON 内部量化算子库，DTK wheel 分发，非公开开源项目）

- 来源：内部 wheel `lmslim 0.4.0+das.opt1.dtk2604.torch290` 系列
- 本地路径：`hcu_adapter/slimquant.py` 中 `_w4a8_moe_kernel`——自
  `fused_moe_kernel_int4_w4a8` 移植；该文件其余部分（checkpoint 解析、
  safetensors shim）为 HYGON 原创。

## 3. 登记规则速记

- 外部开源（MIT/BSD/Apache 等）：保留原声明 + 本表登记，不加 HYGON 头。
- HYGON 内部跨仓移植：本表登记固定 commit；有实质修改的文件加
  HYGON Copyright + `Modified by`（H2 样式，如 `engram_gate_triton.py`）。
- 纯原创：文件头两行（Copyright + SPDX-Apache-2.0），脚本
  `tools/compliance/add_hygon_headers.py` 可批量补齐并幂等跳过已有头。

### SGLang Mamba state scatter（Apache-2.0）

- 来源：sgl-project/sglang，commit `baa9befa381511cd4d56f83980951e5a45fffc6d`。
- 原路径：`python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py`。
- 本地路径：`hcu_adapter/kernels/mamba_state_scatter_triton.py`。
- 修改：仅将 request / element-block 的 CTA 映射展平到 grid x；保留 source-row、
  step/destination/source bounds、64-bit offsets、masked read/write 与原函数参数 ABI。

### SGLang TileLang mHC（Apache-2.0）

- 来源为 SGLang 0.5.22 的 `python/sglang/kernels/ops/layernorm/mhc.py` 和
  HYGON-AI/sglang-plugin-das 的 `hcu_sglang/kernels/mhc.py`（提交 `7d11ad2`）。
- 本仓在 `sgl_kernel/mhc_tilelang.py` 中适配 Wave64 归约、线程布局和二维网格，
  在 `hcu_adapter/features/glm53_determinism/sglang_tilelang_mhc.py` 中适配入口和调用参数。
