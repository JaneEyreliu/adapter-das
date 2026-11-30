# CI 分层设计（MR 快速自动测试）

> 触发矩阵、post-merge、HCU 资源规则和 SGLang 升级流程见
> [ci-execution-plan.md](ci-execution-plan.md)。本文保留当前已经落地的门禁、
> 工具入口和历史实测账，不把规划中的能力当作已接入能力。

> 本文记录**当前已经落地的门禁与实测账**；精度→功能→性能、运行态路由统计、
> 统一报告和代码退役的目标方案见 [test-route-governance.md](test-route-governance.md)，
> 分阶段工程任务见 [test-route-implementation-plan.md](test-route-implementation-plan.md)。
> 目标方案未落地部分不得在本页当作当前能力宣称。

目标：**别人提 MR → 分钟级自动反馈**。约束：数值/内核测试必须跑在真实 HCU
（gfx938 + DTK 栈）上，而 托管平台云端 runner 只有 CPU；GPU 在共享节点的
容器里（CI 用自己的容器，不影响他人），不能被 CI 无脑抢占。因此分三层，
层间用不同触发面：

> **宿主定位**：L0 结构门禁零依赖、宿主中立，双宿主共用；L1 / L1.5 的上游
> 单测与 e2e 当前挂在 sglang 宿主树（`--up-tree` 指 sglang 源码树）。vLLM
> 宿主的版本门与验证路径见 [frameworks/vllm032.md](frameworks/vllm032.md) §6。

### 公共检查与宿主标签

公共检查不由宿主标签二选一：`Adapter CPU` 对普通 PR 和已识别的车道标签
运行结构、CPU/编排契约，包含 `test_common_bridge.py`、`test_bootstrap.py`、
`test_runtime_lifecycle.py` 和原有 CPU 选择。该进程使用 `HCU_ADAPTER_HOST=none`
并隐藏设备。HCU workflow 的 build/L0 也随任一车道执行。

| 操作 | 公共检查 | SGLang HCU 车道 | vLLM HCU 车道 |
| --- | --- | --- | --- |
| 普通 PR opened/synchronize/reopened/ready_for_review | 运行 | 不自动运行 | 不自动运行 |
| 添加 `sglang` 或 `ci-sglang`（旧名 `ci-hcu`） | 运行 | 运行 | 不运行 |
| 添加 `vllm` 或 `ci-vllm` | 运行 | 不运行 | 运行 |
| 添加 `ci-all` 或 dispatch `lane=all` | 运行 | 运行 | 运行 |
| 添加其他标签 | 不因该标签重跑 | 不运行 | 不运行 |

标签是一次触发：分别添加两个宿主标签会启动各自车道；按标签分开的 concurrency
组避免互相取消。后续 push 仍走普通 PR 路径，需要新 HCU 结果时重加对应标签
或手动 dispatch。HCU dispatch 的默认 `lane=sglang` 保持兼容；独立的
`Adapter CPU` 可手动运行，HCU dispatch 自身仍运行公共 build/L0。
vLLM 车道保留每文件新解释器及 `VLLM_PLUGINS=none` 的桥契约测试形态，
不能据此宣称真实 Plugin/模型已验收；nightly 的 observe 结果仍只用于分诊。

L1.5 v2/代表矩阵的下列 HCU 计数是**拆分前兼容快照的历史证据**，
该快照包含生产兼容修复（现由 [PR #27](https://github.com/HYGON-AI/adapter-das/pull/27)
单独承载）。工具链 PR 只新增采集、验证和 CI 接线，不修改生产算子或桥；
历史计数不得视为工具分支单独运行的全绿结果，合并生产修复后仍须按实际组合复测。

| 层 | 内容 | 环境 | 耗时 | 触发 |
|---|---|---|---|---|
| **L0 结构门禁** | `ci/l0_gate.py`：全仓 py 语法、.sh LF-only（CRLF 曾静默毁 bash）、密钥扫描、REGISTRY↔docs/env-vars.md↔BACKEND_CATALOG 交叉一致、sitecustomize 引用完整性、example yaml 键合法性、宿主 `sglang.kernels.ops.<域>.<模块>` 深度 import 必带档位注记（`ops-import-depth`：仅包面可走 catalog 分档；2026-11-12 起两种等价写法同查——`import …<域>.<模块>` 直查，`from …<域> import <模块>` 在与域同名或仓内深度 import 证明为模块体时查，同名包面再导出（quantization.per_token_group_quant）豁免）、治理三规则（`glue-numerics`=sitecustomize 无 triton 数学 / `text-patch`=源码补丁必在 TEXT_PATCH_ALLOWLIST / `registry-ops`=register 的 op 必须 catalog）；软警告=裸读 os.environ/CRLF py | 任何机器，零依赖 | <5s | 每次 push / MR（托管平台 CI 云端） |
| **L1 GPU 数值门禁** | `ci/l1_gpu_gate.sh`：L0 + pytest（test_ops_cpu / kernels / adapter）+ 精选 tools 门禁（config 目录、fa3-emu CP 形状、rope 三路一致、aiter-MoE 分发、deepgemm contiguous triton）+ vendor wheel 探针（WARN 级）。门内统一 `export HCU_ADAPTER_HOST=sglang`：pytest 与工具的命令行没有启动线索，bootstrap 不再按已安装的包推断宿主（2026-11-30）；l0 / cpu / vendor 等需裸跑的段自行覆盖 `none` | HCU 容器，1 卡，自动挑空闲（VRAM<5%） | 5-15min | 容器侧手动/定时执行，结果回帖 MR（自动化触发器随托管平台重接） |
| **L1.5 上游单测精选（已落地 l15_upstream 段）** | sglang 官方 `test/registered/attention/unittests` 的 dsa+kda+dense+mla 四目录（`-k "not tilelang"`）：**88 绿/2 排除/101 合法 skip（fa4/flashinfer/trtllm 平台性）/208 子用例，暖缓存 ~1min、冷缓存 ~35min**。首役战果（2026-10-17）：五修打通——shfl `__shfl_*_sync`→非 sync（dpsk_v4_topk 编译复活）、`get_mla_metadata` 新 API、`flash_mla_with_kvcache` 输出秩随输入、flashinfer `_grouped_size` ABSENT+deny 组合、`attn_backend_gate`（fa4/flashinfer 构造期 ImportError→kit 优雅 skip）。mla 加餐（2026-10-18）：首跑 8 失败同根——flashmla 后端 unified 模式的 extend 路径整体委托 flashinfer 父类（`forward_extend`→`super()`），flashinfer 桩 `__getattr__` 记 FAIL；修法=桩内 `_hcu_stub_raise`（unittest 栈帧→SkipTest，serving 栈保持 NotImplementedError），8 失败→25 合法 skip、26 绿全保（flash_mla 移植面获正面检验）。**判定：MTP/fp8-KV/DSA 内核面全绿 → serving 层病在 srt 状态机**。**环境铁律**：容器两份 sglang（pip dist-packages vs `/sglang-v0521` 源码树，serving 与 JIT include 均指后者）；pytest 必须显式 `PYTHONPATH=/sglang-v0521/python:$ROOT`（缺一静默测错树/adapter 不加载）+ `-e HCU_DEEPGEMM_BRIDGE=1`；**多线放大版（R-17 三绑定铁律）**：rel/v0.5.22 线的一切门禁须在 `/sglang-v0522` 树+对应容器跑——`ci/l1_gpu_gate.sh` 已支持 `--up-tree <path>`/`HCU_UP_TREE` 显式指树（指定不存在即 loud fail 不静默落回自动探测），错树假绿=双线模型第一杀手；JIT 内核首编 ~5min/颗（ninja 编译非挂死）。tilelang 两用例=DTK 0.1.12+dtk2604 warp 划分 bug（threads=384→6 warp 不整除，编译期 InternalError），平台已知红待 DTK 修 | HCU 容器，1 卡 | 暖 ~2min / 冷 ~35min | 与 L1 同车（`ci/l1_gpu_gate.sh` l15_upstream 段自动发现上游树，无树则 SKIP） |
| **L1.5b 上游机制目录（l15_mech 段，R-14 批 A）** | unittests 六机制目录 gdn/hybrid_linear/mamba/swa/lightning/dsv4（旧树无目录自动 SKIP），env 契约同 l15_upstream（`PYTHONPATH=/sglang-v0521/python:$ROOT` + `HCU_DEEPGEMM_BRIDGE=1` + `-k "not tilelang"`），另加 `-rs` 列 skip 理由。**known-fail 预算绊线**：段判绿按计数不按 pytest rc=1——`passed≥90 且 failed≤42`（基线 38/99 的 ±10%）才 PASS，越线/超时(124)即红进 FAILS，防"登记失败"膨胀成"回归自由"；账本见下节。首跑 826s（dsv4 JIT 败三连不缓存，每跑重付编译尝试） | HCU 容器，1 卡 | 暖 ~5-14min | 与 L1 同车（`ci/l1_gpu_gate.sh`） |
| **L1.5 v2 manifest 影子段（已落地，默认 observe）** | `tests/manifests/l15_v0522.json` 固化 Attention/Mechanism selector 与 Batch 1–4 候选；`tools/l15_manifest.py` 提供 validate/inventory/collect/verify/run，并按同名 pytest 模块确定性拆分进程、用插件 JSON 合并精确 nodeid 结果。分类快照包含 3292 个精确 nodeid：**3182 contract-green、106 platform-skip、4 diagnostic-known-fail，0 unobserved**。Normalization 修复后 RMSNorm **2033/2033**、fused-add RMSNorm **560/560**、后端 parity **14/14**；Sampling scalar 兼容基线 **54/54**（平局精确-k 的补充验证见 PR #27）；Attention 为 88 passed/13 platform skip，KV store 316/316（2026-11-19 起移出 CI 选择集：该组直测上游 JIT 算子 store_cache，上游 AMD CI 自持；手工复跑：`pytest <up>/test/registered/kernels/ops/kvcache/test_store_cache.py`），RoPE 2/2。4 个 diagnostic 为 DSv4 数值、两项 CuTeDSL 工具链路径和 GDN 长链；MLA FP8 `fp8e4b8` 因目标架构不支持且生产使用 `fp8e4nv`，归入 platform-skip。结果以紧凑格式写入 `l15_v0522_classified.json`（10 个 source group 保存精确 nodeid，skip/fail 等差异放入稀疏 `test_overrides`）与仅含计数的 classification report；工具读取时展开成原有逐 nodeid 语义。`contract-green` 仍不等于 kernel route 覆盖，`core-green` 须另补 route evidence。当前 CI 默认收集 `current,batch-1,batch-2,batch-3,batch-4`，manifest 路径保持 observe，不替代旧目录门。 | HCU 容器，1 卡执行；双卡通信另见 L1.5-comm | 依 source group/冷 JIT 而定 | 与 L1 同车，默认非阻塞 |
| **L1.5 五类代表矩阵** | `tests/manifests/l15_family_matrix_v1.json` 当前固定 Dense/MLA/MoE/量化/Mamba 共 **58 个**无权重 case（Dense 10、MLA 17、MoE 14、量化 10、Mamba 7）；`tools/l15_family_matrix.py` 严格运行安全 pytest nodeid，逐 case 输出 argv、超时和结果 artifact。2026-11-11 完整候选为 **58/58 PASS**，共 219 个 pytest 节点，源码完整性通过；它补足“行为族代表性”，不替代真实模型 L2，晋级 core 仍需 route evidence。 | HCU 容器，恰好 1 卡，无模型/服务/网络 | 依冷 JIT，逐 case timeout 1200s | `L15_FAMILY_MATRIX_MODE=observe|blocking` 显式启用，默认 off；可用 `L15_FAMILY_MATRIX_FAMILIES` 选族 |
| **L1.5-comm 双卡通信（独立层）** | 固定 3 case、显式两设备、safe argv：CP AllGather 两 rank 四形状 **passed**；Aiter AR stress 因 vendor custom-AR 动态库符号不兼容 **skipped/platform**；AR+RMSNorm fused 在 rank 子进程/通信清理阶段失败，保留 **diagnostic-known-fail**。observe 汇总为 1 passed/1 skipped/1 failed；无 `core-green`，blocking 不自动申请第二张卡。 | HCU 容器，恰好 2 卡 | 依 vendor 初始化而定 | `L15_COMM_MODE=observe|blocking` 显式启用 |
| **L2 e2e** | 0.6B 四判定（launch/生成/锚点/长文）+ 多卡项（AR/EP/PD）= `tests/tools/run_model_suite.sh` / cookbook 配方 | HCU 容器，1-2 卡 | ~1h | 夜间 / 发版 / 手动（勿挂 MR，太慢太占卡） |

> **2026-11-19 决策：L1.5 上游注册用例默认退出 CI（`L15_UPSTREAM_MODE=off`）。**
> 这些用例触发的是上游自己的 JIT kernel（`sgl_kernel_jit_*`：kvcache 7 个行宽、
> dpsk_v4 ×3、concat_mla_absorb_q、fused_metadata_copy、causal_conv1d……），上游 AMD CI
> 已在 AMD 硬件上自持；冷容器在 `l15_exact` 里为 17 颗内核付出约 16 分钟编译，是纯迭代
> 延迟（验收轮 5 实测）。门禁 CI 只跑 adapter 自己的面（L0 / L1-CPU / L1 kernels+gates /
> vendor）。需要时手工或夜间复跑：`L15_UPSTREAM_MODE=manifest bash ci/l1_gpu_gate.sh
> --up-tree <tree>`（manifest 精确 nodeid + 五家族矩阵），或 `L15_UPSTREAM_MODE=dirs ...`
> （旧目录制 l15_upstream/l15_mech）。上游 JIT 算子单测 `kvcache-store`（316 case）同时
> 从 manifest 选择集移出，手工命令见上表 L1.5 v2 行。

### 启动就绪严格入口（2026-11-03）

`bash ci/l15_readiness_gate.sh /path/to/sglang` 强制真实单卡 HIP 预检、
源码绑定和逐 nodeid/subtest 判定。2026-11-11 候选 `ba7cd2c` 完整执行五家族
58 case（219 个 pytest 节点），全部通过，前后社区源码字节审计通过。
该入口拒绝 skip/xfail/xpass、缺失报告和 collection
失败；旧 observe/预算分诊结果不能替代它。

本轮完整矩阵原始报告、逐 case outcomes 和源码归档保存在仓库外，证据包
SHA256 为 `558624986541b8436dd960f49aa01c3ce17f5f8d63bd599bff038061438118bd`。
社区固定 commit 为 `baa9befa381511cd4d56f83980951e5a45fffc6d`。
L1.6 候选 `bb3e4f3` 的五类 dummy 与一个真实 checkpoint 共 12 个 eager/graph
任务全部通过；真实权重的 8 个资产字节绑定和源码审计通过。该轮 L1.6 证据包
SHA256 为 `18e165fb9e0cb623da3dbb39bb7a0547a13bc341a4ceedac9cbb79e22c4fa901`。
这些结果证明指定配置的启动和基础生成，不表示完整模型精度或所有模型通过。

随后合入上游 `23f6051` 的构建/打包更新。GPU 受测运行时代码、工具、kernel 用例和
manifest 保持不变；新增打包验证后，远端隐藏 GPU 的 CPU 回归为 **407 passed、
34 skipped**。双 wheel 实际构建验证开发版 public pin 和同戳构建的精确互锁，
不安装 wheel 的运行时依赖，不将其视为新 Torch/DTK 组合的模型启动证据。

真实 Engine 的 dummy/真实 checkpoint eager/graph 冒烟见
[l15-readiness-plan.md](l15-readiness-plan.md)。升级串联入口为
`python3 -m tools.l15_upgrade_check`，执行静态漂移审查、严格组件门和模型冒烟；
参数、已审查差异的接受方式及静态覆盖缺口见
[upstream-watch.md](upstream-watch.md#手动升级验证入口)。
全部 GPU 工作仅在指定的远端空闲节点执行。

2026-11-03 原样源码迭代：严格组件和模型入口增加 Git blob 字节完整性检查，
已有改写在 GPU 预检前拒绝，执行后改写也不能算通过。当时共享社区树审计
发现 30 个历史改写文件，因此旧通过记录只证明旧组合，尚不满足新要求；
详见 [源码完整性门禁](history/l15-readiness-202611-log.md#源码完整性门禁)。

### L1 日志已知噪音（上游/镜像层，不影响判定）

以下行来自**上游 sglang 的探测性导入**或**镜像内 DTK 运行时**，不是 adapter
缺陷，gate 判定不受影响（2026-11-19 容器验收轮核实）：

| 日志行 | 来源 | 处置 |
|---|---|---|
| `Could not open /var/log/hylog/.` | 镜像 DTK 运行时 banner 探测（容器无该目录） | gate 序言已 `mkdir -p` 消音；根治在镜像侧 |
| `Ignore import error ... inkling: No module named 'quack'` | 上游模型注册表逐个 try-import 各模型族，inkling 需 quack 轮子（镜像未装、该模型不在验证矩阵） | 上游自捕获自忽略；装 quack 轮子即消，无需求则留 |
| `Failed to import from custom_ar with ImportError('sgl_kernel.allreduce: HCU custom AR retired ...')` | **我方退役桩按设计发声**（R-01：AR 档=aiter.dist GraphSafe，NCCL 为上游自带路径），被上游 custom AR 探测的 except 臂打印 | 设计行为——退役声明就该被看见；AR 实际走 GraphSafe/NCCL |
| `Failed to import pynvml` | 上游探测 NVIDIA NVML（HCU 镜像无、也不应有） | 上游自处理；无需安装 |

## L1.5b KNOWN_FAILURES 账本（l15_mech 六机制目录，2026-10-19 首跑分诊）

基线（容器 g53-tp8，新镜像 sf_b075-20261018-0048，/tmp/l1_mech_first.log）：
`38 failed / 99 passed / 15 skipped / 173 subtests passed in 826.58s`。失败共六族
逐族登记零静默；族级件数按 `--tb=line` 错误行聚合（与 pytest 总数 38 有 ±1 的
短汇总/栈重复计差，不影响归因）：

| # | 族 / 件数 | 症状（错误行在案 /tmp/l1_mech_first.log） | 归因 | 去向 |
|---|---|---|---|---|
| K1 | gdn test_gdn_cutedsl_ring_verify ×2（test_wide_vec_batch / test_ilp4_small_batch） | cuteDSL 编译错：`llvm.call op operand type mismatch: 'ptr<1>' != 'ptr'`（cutedsl_gdn_mtp_ring.py:2474，确定性、非数值） | **平台工具链**：cuteDSL→LLVM lowering 给 operand 0 加地址空间限定与被调签名失配（DTK cute-dsl 面，与 conv1d-flake 同类 codegen 嫌疑） | 随 cute-dsl/DTK 升级重跑；不修上游 |
| K2 | dsv4 JIT ×3 | `Failed to build JIT module sgl_kernel_jit_dpsk_v4_metadata`（ninja + `retry() exceed` ×3） | **平台**：DPSK v4 metadata JIT 源对 gfx938 编译栈不兼容 | 随 DTK/上游 JIT 源更新重跑 |
| K3 | dsv4 subtest ×1 | `ValueError: Memory attributes {'l1c_evict_priority'} not supported for generic -> rmem copies` | **平台**：本机 triton/ROCm 无该拷贝专用 op | 随 triton 轮更新重跑 |
| K4 | dsv4 页表形态 ×10 | `AttributeError: 'NoneType' has no attribute 'shape'` @ adapter `flash_mla.py:125`（`block_table=None` 未覆盖） | **桥失配**：emu flash_mla 只收页表形态，None 表（连续 KV）路径缺 | 候补 R-11 flash_mla/dsa_mqa_logits_emu 面承接清单 |
| K5 | dsv4 数值 ~20 | `Tensor-likes are not close!`（dsv4_attention.py:910 ×9 / :1689 ×1） | **数值面待深查**：dsv4 native backend 或受 K2 连带走兜底后数值可疑 | 深查另立；不设晋级门 |
| K6 | mamba2 triton ×3 | decode 页界/bsz1-prefix 数值失配（backend='triton'：mamba2_decode_page_boundary / bsz1_nonzero_prefix / runner_cuda_graph 页界） | **自研 triton 档已知面**：页界形状敏感性，与 conv1d-flake 同族嫌疑未证 | R-11 / conv1d-flake 桩跟踪面 |

15 skipped 全数合理（第 2 跑 `-rs` 实列）：gdn/swa 的 test_flashinfer.py ×14
= `CUDA + flashinfer are required` 平台性 skip + 1 件 flashinfer linear GDN
SM90/SM100 门——与 L1.5 的合法 skip 同类，零非预期。

### L1.5c 批 D 功能面直跑分诊（2026-10-19，validation-host-18/BW1101 实测）

环境：validation-host-18 容器 `nsa-tp8`（BW1101 8 卡可见，实测用 GPU4；正确性
有效、性能不迁移），adapter 树=快照 `/root/hcu_t2_r14`（=master 40c2808，
tar 直灌），上游=/sglang-v0521，env 契约同 L1.5b。批 D=「import 即 SKIP
清查 + 可跑面分级」，原定 validation-host-26 场地，因占卡转 validation-host-18。

| 批 D 目标 | 件数/测数 | 三态处置 |
|---|---|---|
| unit/disaggregation（PD 分离 unit 级） | 33 文件 → **515 passed+157 subtests**，rc=0，124s | **直跑全绿**（零 skip，连 mooncake/nixl bootstrap 件也过——mock 层完整，库依赖只 import 不连网）；进 L1 候选段 |
| spec/dspark（MTD 投机解码纯单测） | 13 文件 → **156 passed+43 subtests**，rc=0，121s | **直跑全绿**（kernel_parity/ragged_verify GPU 形状门在 BW1101 实测过；R-14 预期「可能有真实发现」未兑现=好消息）；进 L1 候选段 |
| mock_model self_* canary 七件 | 7 文件 → **23 passed**，rc=0，375s | **直跑全绿**（mock 拓扑自洽：wiring/canary/install/oracle/torch_vs_ref/sampler hookpoint/perturb next_token_swap）；零适配即跑，进 L1 候选段 |
| hicache 其余 10 件 | 1 skip + 3 快错 + 6 挂 | **umbp**=合法 skip（上游自检 `UMBP HiCache requires ROCm` 逻辑不认本环境）；**spec_file/file_backend/3fs**=HF gated 401（要拉 meta-llama config，上游测试设计依赖外部 HF 令牌——登记不做，除非配 HF_TOKEN）；**mooncake×2/storage/attach_detach/variants**=挂 mooncake 类服务连接（登记不做/改造需 mock 服务）；**pp_with_hicache/qwen35_hicache**=boot 级→批 E |
| spec/dflash 主件 | 2 文件 | **全部 E+挂**（test_dflash 19 测全 setup-E 后超时；muse_glimmer gsm8k 件无输出超时——疑 boot/HF 数据依赖，根因待逐件）→ 归批 E 三态处置，批 D 无可直跑件 |

批 D 小结：可直跑面 = **PD 分离 33 + dspark 13 + mock canary 7 文件，
694 测+200 子测全绿**（零适配零 skip）；hicache/dflash 的外部依赖面
（HF 令牌/mooncake 服务/boot）全部登记不做或移交批 E，零静默。
L1 纳入建议：三绿段合并为独立 `l15_units` 段（合计 ~10min，随批 B/C
定位后一批进 gate 脚本）。

### L1.5d 批 B/C 模型族件分诊（2026-10-19，validation-host-18/BW1101 实测）

环境同 L1.5c（GPU4，快照 40c2808，env 契约同 L1.5b）。逐文件刀（单件
120-180s 超时），24 unit/models 文件 + 6 kernels/ops 文件 + dsv4 子目录。

**批 B（unit/models 族件）——23/24 绿，1 挂**：

| 族 | 结果 |
|---|---|
| **GLM-5.3-Next 五件（生产主线）** | **全绿**：bfg_fusion 3P+27 子 / modelopt 4P+8 子 / glmmoedsa_correction_bias_fp32 9P / glm_moe_gate_fp32 1P+2 子 / nextn_moe_ptpc 10P——R-14 最高价值项（生产模型零契约面）达成正面覆盖 |
| DSv4 五件 | rope_policy 2P+2 子 / unified_fp8_q_pair 12P / mxfp4_requant 4P 全绿；amd_fused_mhc 11P+2S+5 子（skip=gfx95+aiter mHC 门）、amd_wo_a_bf16 4S（skip=「requires ROCm」——上游 AMD 门在 cuda 语义壳下不认 HCU，合法登记） |
| qwen3_5 四件+2 | modelopt_fp4 8P / mtp_quant_config 8P / packed_weight_loader 7P / pipeline_parallel 5P / embedding_registration 4P / qwen4_exp_ple_table 20P+1S（skip=host page table 器件门）全绿 |
| KimiK3 三件+k25 | packed_modules_mapping 1P / vision 26P / **kimi_k25 55P（超底数加收）**全绿；**bfa_overlap 挂**（首测点后无输出，120s 超时，疑 bfa 重叠调度等待面——batch E 逐件归因） |
| Hunyuan | v4 4P / v4_nextn_weight_loading 1P / **v3_nextn 4P（超底数加收）**全绿 |

**批 C（kernels/ops 族件）——真发现两族，绿面少**：

| 件 | 结果 | 归因 |
|---|---|---|
| test_glm53_shared_expert_fusion | 2S | 合法：上游自检「validated only on gfx950」——**GLM-5.3 融合内核面在 BW1102(gfx938) 同样只有 skip**，构造/路由面由批 B bfg_fusion 三测守 |
| test_dsv41_prefill_sparse_indexer | 4S | 合法：DeepGEMM paged sparse MQA 需 SM100 |
| dsv4/ 子目录 | 18S rc=0 | 全合法（gfx95x SMB 门类） |
| test_dsv4_q_rope_store | **8F/2P** | 6× 数值不等（test:71）+2× JIT retry 耗尽（common.py:3696）——**dsv4 数值族真发现**（与批 A K5 同面） |
| test_dsv4_indexer_quant | **16F+teardown 挂** | `V4 fp8 dequant error out of tolerance`（数值）+`RuntimeError: positions must be int32`（dtype 契约失配）——**dtype 契约=桥候选失配点**；挂点=失败后 teardown 不退 |
| test_deepseek_v4_compress_state_runtime_shapes | 2P/4F+teardown 挂 | `Failed to build JIT module sgl_kernel_jit_dpsk_v4_compress_plan`@gfx938 ——**批 A K2 同族**（dsv4 JIT 两个模块都编不过） |
| test_deepseek_v4_compress_plan_bounds | 挂（无输出） | 同源 compress_plan JIT 编不过连坐（首测即重试旋死） |

**批 B/C 小结**：批 B 几乎全绿=模型族构造/路由/加载契约面健康（生产主线
GLM-5.3-Next 首次有正面单测证据）；批 C 把 dsv4 内核面真缺口收全——
KNOWN_FAILURES 延伸 K7（dsv4 数值族：q_rope_store 6+indexer_quant 1+
批 A K5 ~20）、K8（dtype 契约：positions int32）、K2 扩（compress_plan
JIT）；teardown 挂两处随 K7 深查役一并处理。L1 纳入建议：批 B 绿面
22 文件进 `l15_units` 段（bfa_overlap/批 C 文件暂不进，负面面留
KNOWN_FAILURES 跟踪——批 C 数值族修复后再转正）。

### L1.5e v0.5.22 树首跑分诊（R-17 升级适配役普查，2026-10-19，validation-host-26/baa9bef）

树=/sglang-v0522（浅克隆 v0.5.22 tag），adapter 快照=当前 master，
env 契约同 L1.5b，GPU4。上游 .22 自带 KNOWN_FAILURES.md（四类账+「未
登记即回归」判红标准），HIP 新件全带 gate 理由。

| 面 | v0.5.21 基线 | v0.5.22 首跑 | 判读 |
|---|---|---|---|
| mech 六目录 | 38F/99P/15S/173 子 | **41F/101P/29S/179 子**（697s） | **零例绿变红**；+14 skip=新增 dsv4 HIP 件（ROCm-only/gfx950 门）合法；41F 构成=K4 flash_mla None×10+K5 数值×10+**JIT 编不过 ninja×18（.21 仅 3，c2_512_64_128 等 .22 新 JIT 模块全编不过@gfx938）**+retry×4 |
| PD disagg unit | 33 文件 515P+157 子 | 43 文件 **699P+344 子全绿** | 上游扩面+205 测零适配直跑 |
| dspark | 156P+43 子全绿 | 144P+41 子+**1E** | 新 error=`Server process exited with code -9`（起 server 用例被杀，OOM 类待归因，单件） |
| mock canary 七件 | 23P 全绿 | **rc=4 collection 炸** | **.22 真新雷=破损桥名单实锤**（见下） |
| 批B unit/models | 23 绿/24 | **全绿且测数涨**（bfg 3+27→5+37、glmmoedsa 9→5、ptpc 10→11、hunyuan_v4 4→3——上游调了测数） | 模型族构造/路由契约面 .22 无破坏 |
| 批C kernels/ops | K7/K8/挂 | **老病全在**：indexer_quant 15F+挂、q_rope_store 2F+挂（.21 8F→2F 收窄）、compress_plan_bounds 挂、compress_state 1P/3F+挂、bfa_overlap 挂 | 数值面收窄但 teardown 挂照旧 |

**v0.5.22 破损桥名单（适配役工作面，按 P0 排序）**：
1. **memory_pool.py `kv_fix` needle 失配**（text-patch 点漂移）——sitecustomize
   启动即 RuntimeError（governance §3 响亮失败按设计工作），**serving boot
   同炸=rel 线 P0**；
2. **`add_norm.apply_flashinfer_allreduce_fusion` 符号消失**（.22 重构
   layer_boundary.residual）——ar_norm 融合 seam 漂移；
3. **dsv4 JIT 家族编不过扩面**（gfx938 编译栈 vs .22 新 JIT 模块 18 处）——
   K2 家族从 3 件涨面，P1 评估逐模块；
4. dspark server -9 单件归因（P2）+ canary 测试文件改名（脚本硬编码路径随
   .22 更新即可）。

结论：**v0.5.22 单测问题不算多**——机制面老族同构零新红，模型族面全绿，
真增量=两根 needle/seam 漂移（其一 boot 级）+JIT 家族扩面；适配役从
P0 两根漂移点开工。

### L1.5f v0.5.22 适配役余项收口（2026-10-19，validation-host-26）

**rel 线 L1 全门 GREEN（gpu=4，`--up-tree /sglang-v0522`）**：l0/cpu/
kernels/l15_upstream/l15_mech（预算绊线 38F/99P PASS）/五门禁/vendor 全过
（/tmp/l1_rel22.log）——R-17 验收 1 的门禁面达成。mech 段 38F/99P 比普查
（41F/101P）少 3 失败：适配后 sitecustomize 装配走得更远（kv_fix 不再中断
install 链），后续桥生效所致，非回归。

**P1 dsv4 JIT 家族定性（三根错，五个模块）**：
| 根因 | 模块（ninja 行数） | 定性/去向 |
|---|---|---|
| **CUB 头缺失**（`cub/block/block_scan.cuh` not found ×7+block_load ×3） | dpsk_v4_metadata ×14 / compress_plan ×12 / c1_decode ×2 / c2_512_64_128 ×2 | **容器缺件非代码病**：CUB 是 header-only，补 include 路径即可能整族转绿（30 失败行的根）——报镜像/DTK 轮需求，修复后 mech 预算应大幅收紧 |
| **hipcc 分解语法缺口**（`cannot decompose class type 'const uint2'` ×12 + anonymous union ×8） | causal_conv1d_precise_math_bf16_t ×6 | DTK hipcc 语言特性缺口——报 DTK（与 conv1d-flake 同域），短期无解 |
| cuteDSL llvm.call lowering ×4 | （gdn cutedsl） | 已知 K1 |

**P2 dspark -9 归因**：`TestDSparkDPSpecPrefillCoordination.
test_mixed_prefill_and_speculative_peer_match_isolated_outputs` setup 起
server 被信号 9 杀（boot 资源类，OOM/杀组）——非适配桥问题，登记批 E
（多进程 boot 面）随批 E 逐件三态处置。

**上游新 plan seam 评估（R-09① 终态定案）**：.22 消费链=
`RMSNorm.forward_with_allreduce_fusion` → helper `_use_aiter` 分支 →
`tensor_model_parallel_fused_allreduce_rmsnorm` → `GroupCoordinator.
fused_allreduce_rmsnorm`（ROCm/HIP Only）→ `ca_comm.fused_allreduce_rmsnorm/
custom_fused_ar_rms/fused_ar_rms`——**与我们 R-09① serving A/B 验证过的
同一 aiter GraphSafe 面**。R-09① ar_norm 桥在 .22 被上游原生完整接手：
适配役的 ARM 降级即终态（非过渡态），HCU 侧唯一条件=ca_comm 环境就位
（现役）；我们包的 `_fcf` DISPATCH 在 .22 成死代码（保留无害，.21 仍活跃）。
ar_norm 桶晋级动作在 .22 线从「我们翻默认」变为「上游默认开+验证 HCU 通」。

**R-09①②③ 在 .22 线的处置更新**：①终态如上；②③（quant_aiter 桶/
R-04 面）不受本重构影响，仍按各自节拍。

### L1.5g CUB/uint2 两根实测治愈——cuda-mocker 配方（2026-10-19，validation-host-26）

L1.5f 三根定性表中的 **CUB 头缺失根**与 **hipcc uint2 分解缺口根**实测
同配方治愈（无需装任何库，全部用盒上现有件）：`/opt/dtk/cuda/cuda-12` 是
DTK 的 **cuda-mocker**（虚拟一层 CUDA 语义、底层 HIP，与 adapter 哲学同
构）。cuteDSL 根（K1）不受影响仍账。

**为什么不能只加 include 路径**：CPATH 直指 mocker include 后 `block_scan.
cuh` 能找到，但 mocker 的 CUDA 头（`vector_types.h` 等）与 hipcc 隐式进场
的 HIP 头（`amd_hip_vector_types.h`）对 `int2`/`dim3` 双重定义冲突——两套
向量类型互斥，必须整译层切换而非拼凑。

**正解=dcc 的 CUDA-12 兼容模式**：mocker 的 `bin/nvcc`（perl 壳）调
`$ROCM_PATH/llvm/bin/dcc` 并自动附加 `-dcccuda12 -cuda-path=<mocker 根>`；
此模式下 CUDA 语义原生（`cuda_fp16/bf16/fp8.h`、`cuda/std/*`、CUB 全套
齐备）、HIP 头不自动进场，冲突源头消失。`sgl_kernel/utils.cuh` 是规范双模
文件，纯 CUDA 分支直接可用。

配方三件套（全部环境级，零 sglang 修改；镜像固化步骤见
[bootstrap.md](bootstrap.md) §4b）：
1. 合成 ROCM_HOME 根：`bin/hipcc` 转接壳（剥 `-DUSE_ROCM`/
   `-D__HIP_PLATFORM_AMD__*`，追加 `-DSGL_CUDA_ARCH=750`，转投 mocker
   nvcc）+ `include`→mocker include、`lib`→/opt/dtk/lib 两软链；
2. `ROCM_HOME=<合成根>`（sglang JIT toolchain 的 `rocm_home()` 第一优先
   级，编译器与 include/lib 发现一并接管）；
3. `LD_PRELOAD=/opt/dtk/cuda/cuda-12/lib64/libcudart.so`——mocker 版
   cudart（`__cudaRegisterFatBinary` 等 fatbin 注册符的提供方，dlopen 时
   进程内必须有它；底层转发 HIP）。

**证据**（validation-host-26 容器 /tmp/rocm22-mock 作坊版，2026-10-19）：
- dpsk_v4_metadata（CUB 依赖）：编译→链接→dlopen→`run` 符号导出全绿
  （`LOAD_OK tvm_ffi.module.Module` / `RUN_FN ffi.Function`）；
- causal_conv1d bf16 precise_math（uint2 依赖）：同配方 LOAD_OK + **数值
  对拍 PASS**（batch 形态 F.conv1d 参考，max_abs_diff=9.4e-3 < 2e-2 bf16
  阈）。

**连带与后续**：
- `SGL_CUDA_ARCH=750` 的语义依据：mocker 把 gfx938 映射为
  `__CUDA_ARCH__=750`（static_assert 匹配），<900 使 `SGL_ARCH_HOPPER_…`
  门保持关闭——与 HIP 分支强制 0 的行为一致，无 Hopper 专属路径误开。
- mech 预算重锚预告：41F 中 CUB 族（dsv4 metadata/store/c1/c2）与 conv1d
  族复跑将翻绿；38F/99P 基线待全量复跑后重锚收紧。
- deepgemm 桥冲突：deepgemm `get_dtk_version(ROCM_HOME)` 在合成根下拿不
  到版本而拒装（非致命 traceback）——`deep_gemm_dtk.py` 应改读 DTKROOT
  （adapter 小改，待单测随役）。
- 生产落地=镜像固化合成根 + adapter 侧收编两个 env；手工配方已可先行
  自救。

### L1.5h cuda-mocker 配方跨环境战役与锚定待跑（2026-10-19 晚，validation-host-18/validation-host-26）

L1.5g 作坊验证后跨环境推广实测，**配方三关再证成立+两个坑修复+一个硬边界
发现**；带配方的 mech 锚定复跑因机时未落，等 validation-host-26 空卡（资产已备）。

**配方在第二环境三模块全过**：validation-host-18 新容器（sf_b075 镜像）同配方下
metadata（cache 复刻+补链）与 **compress_plan（c_plan.cuh，uint2 分解缺口
族第三颗）**补 ninja 编译链接全过、conv1d 装载过——三模块横跨两机两镜像
族，CUB/uint2 两根的配方修复面坐实。

**坑一（已修，回写 L1.5g/bootstrap 配方）**：deepgemm 读
`<ROCM_HOME>/.info/rocm_version`，合成根缺该文件时 bridge 拒装并连坐
kernels 段 14 测（w4a16_deepgemm 全家）——`cp -r /opt/dtk/.info <合成根>/`
即消。**坑二（即 L1.5g 壳本体）**：壳必须剥 `-DUSE_ROCM`/
`-D__HIP_PLATFORM_AMD__*` 并注入 `-DSGL_CUDA_ARCH=750`（mocker 将 gfx938
映射为 750），漏一条则回到 HIP 头双定义/hipcc uint2 语法缺口（validation-host-18 首轮
壳版本错配复现过全套指纹，反向验证了根因分析）。

**硬边界修正（2026-10-20 锚定轮推翻前判）**：先前"sf_b075 × validation-host-18 宿主
= HIP init 死锁、同款镜像跨机物理不可行"是**误诊**。真根因双因素：①容器
未挂宿主 `/opt/hyhal`（HAL 缺失，bw47 战已证同型）；②冷 `~/.cache/tvm-ffi`
触发 tvm_ffi 选件构建器**自锁**（fork 子进程再 import torch/HSA，父子互
poll pipe 永挂；指纹=poll+renderD fd 全开+hsakmt shm deleted，与旧"死锁"
完全同构）。同款镜像 sf_b075-20261018-0048 + `--privileged` + hyhal 挂载
+ tvm-ffi cache 播种后，validation-host-18 DC=8 秒出、REAL_INIT_OK、全门可跑。
"镜像↔宿主配对"不成立；成立的是**镜像 × 挂载面 × cache 温度**三件套
（判别探针保留：60s device_count + 真张量乘二连）。tvm-ffi 侧官方逃生门
`TVM_FFI_DISABLE_TORCH_C_DLPACK=1`；cache_export/import 已把 tvm-ffi/
torch_extensions 收进标准种子。

**顺带治理两笔**：①共享盘 `/root/hcu_t2`（validation-host-26 在役树本体）是**非 git
旧版同步树**，其 ci/l1_gpu_gate.sh 无 --up-tree（自动探测逮烘焙 v0521 触
发 .22 适配层×.21 树 import 死锁）——已从 HEAD b64 刷新 ci/tests/docs 三
目录修平（sgl_kernel/sitecustomize 在役件未触碰；**validation-host-26 侧建议尽快
git 化或重同步全树**）。②gate 位参在 `sh -c` 双跳里会被 `2 >` 吃成 fd
重定向（GPU 位参丢失 silently 跑 auto-pick）——调用统一
`[GPU] --up-tree <path> >log 2>&1` 形态。

**锚定已跑（2026-10-20 validation-host-18 复活轮；validation-host-26 满载 → 按"重建容器"路线复活
validation-host-18：拉同款镜像+privileged+hyhal+三板斧种子，全配方 env、TSCALE=2）**：
l0/cpu/gates/vendor PASS，mech **38F/101P 与基线持平**——成分对账（GPU1
复跑 `-rf` 名单袋 validation-host-18 `/tmp/diag_mech_rf.log`）**推翻 32F 可治的拆账**：
- `dpsk_v4_topk_v2` **构建失败**（cuda.cu:11 引用
  `TopKKernel<false>::transform_packed`，v0522 头已是 `transform_paged`
  ——针脚失配）→ retry×5 耗尽 → **13 败行 NoneType 连坐** + 4 行 retry
  异常；
- `compress_plan`（c_plan.cuh）**能装但运行期炸**（:562 PrefillPlan，
  套件形状面超出隔离实证形状）×2；
- gdn cutedsl MLIR 地址空间错配 ×3（K1 真红，账不变）+ 数值不 close
  ×11（疑 topk/plan 缺件连坐）；
- **结论修正**：配方路线与三模块隔离实证未被推翻，但 v0522 全链翻绿还压
  **三个未移植模块**——topk（针脚改名，adapter 侧 patch 可治）/ c_plan
  （运行期补形）/ per_token_group_quant（`__HIP_SATFINITE/__HIP_E4M3`
  针脚 + `SGL_CUDA_ARCH=750` 触发 vec 16B 上限静态断言——arch 映射层面
  受限，需降 vec 宽或提映射）。
- **同轮附得（配方揭盖效应）**：kernels **5F/160P**（vs validation-host-26 无配方
  0F/165P）——5F 全 quant bridge 族=quant 模块缺口的暴露面：无配方时
  JIT 工具链不在场→bridge 优雅回退 aiter→绿；有配方 nvcc 在场→真编译
  →硬失败。**配方会揭盖潜伏缺口**，跨机对账必须同配方形态。l15_upstream
  **39F/87P/91sk**（vs 无配方 0F/88P/101sk）：配方把 10 个 skip 翻成真跑
  撞同批缺口（dsa sparse fp8 cuda_graph 族为主；-rf 名单袋
  `/tmp/diag_l15_rf.log`）。
- **预算线重锚建议**：mech 绊线 38F/99P 维持（翻绿未达成，成分账如上）；
  kernels 绊线 0F→容忍 5F quant 族（或先把 u8_bridge 测试钉 env 回退
  态）；l15 绊线待 -rf 名单定族。全门终态 GREEN 前置=三模块移植收口
  （topk/c_plan 归 adapter needle patch，quant 归 R-19 vendor 单）。

### L1.5j validation-host-18 × v0.5.22 × glm53f serving 首跑四门全绿（2026-10-20，R-17 三绑定首演）

validation-host-18 新容器 `g53f-v0522`（模型只读+v0522 树公共盘化
`$HOME/sglang-v0522`+三板斧种子+tilelang 0.1.12），配方=cookbook
§1.6。三 boot 崩点连修（全部 adapter rel 线 commit，详见 models.md 2026-10-20
行）：①`_hcu_check` 穿透式签名（.22 `dcp_size` 针脚，4ec080d）；②镜像烤
508 拓扑 `NCCL_TOPO_FILE` 必须 unset（配方卫生 env，非 adapter 面）；③**R-19③
quant 前判部分推翻**——"per_token_group_quant arch 映射层面受限"仅适用
mocker/nvcc 路线；serving 走的 plain hipcc 路线只有 `__all_sync` 一个未声明
标识符（DTK hipcc 有 `__all`/1 参 `__ballot`、无 mask-form 全家，gfx938 探针
实证），jit_ptgq text patch 三文件全掩码投票换 `__all(pred)` 即治（d5086cf，
语义严格等价=kernel 入口全 lane 活跃）。v0.5.22 把 per-token-group quant 重构
为 JIT custom op 是 .21→.22 serving 面最大单点变化。出分：Berlin/Tokyo 双绿、
单流 10.0 tok/s 确定性×3、c8 ~40 tok/s、~5k tok 双事实检索全对；kernels 门
5F quant 族预期同修（待下轮锚定复跑确认后绊线回 0F）。

### L1.5i bw1000 系列（gfx936/bw47）攻略战——配方跨 ISA 实证+盒级三发现（2026-10-20 凌晨，validation-host-26/18 满载转场）

nmz 双机满载，按用户指示转 bw7（bw47，gfx936/BW1000 系，8 卡空）继续。
**配方跨 ISA 直通**：gfx936 的 mocker 同样映射 `__CUDA_ARCH__=750`（E
探针实证），v3 壳零改动可用；W1 预热跑里 **clang-18/ninja 真实现场**出
现——cuda-mocker 编译链在第二 ISA 点燃。**首次公开仓 bootstrap 演练**：
bw47 从主仓远端匿名克隆 adapter rel@06a4e21（免令牌）+github 独立克隆树钉
baa9bef，双树并置全程零搬运。

**盒级三发现（全数回写 bootstrap §5）**：
1. **宿主 /opt/hyhal 必须挂载**：漏挂=NVML 枚举 8 卡、torch 真初始化
   0 卡的"半配对"假象（枚举走 NVML 提交走 HSA）；挂上即 REAL_INIT_OK。
2. **HSA 栈楔死敏感**：`hsakmt_shared_mem (deleted)` + 主线程 poll 等
   renderD=楔死指纹；触发面=timeout SIGTERM 半途杀 HSA 进程（gate 每
   次段超时都毒化下游，r2-l15/r3-l15/r5-l15 三连复现）与长程 GPU
   churn（kernels 全套跑到 42% 楔死，干净串行无超时也复现）；处置=
   `rm -f /dev/shm/hsa* /dev/shm/hsakmt*` 即愈（免 GPU 复位）。
3. **节律差**：import 面比 nmz 慢 5-10×（tests/adapter 收集实測 241s、
   适配层开机恒定 34s/进程三连不变）——gate 原窗（60/300/900）必超，
   bw47 本地放宽 ×3 后 l0/cpu 首绿。另锁死一条诊断纪律：楔死敏感盒上
   **诊断探针（任何 python）绝不与在跑套件并行**——每次并行探针都在
   抢 hsakmt 段、毒化在跑进程（r4 报废主因，pkill 模式含 "m pytest"
   字样还会自匹配自杀，须按 PID 显式清场）。

**gfx936 的 v0.5.22 锚定数未产出（box 账登记）**：kernels 套件在
gfx936/20261016 镜像 + dtk26.04.1 的 HSA 栈上无法完整跑完（楔死非配方
病，纯 box 账报 DTK/hyhal 跟进）；W1 部分产出=~100 测 6F/1x 面正流
（F 具名清单陪葬于缓冲）。bw1000 系列后续验证等 DTK 栈修复或换镜像代，
配方侧已就绪（壳/软链/.info/环境四件在 bw47 容器内留存）。

### 冷容器初始化控制（三板斧，2026-10-20）

1. **cache 播种**：`ci/cache_export.sh`（热机收割 jit+triton 双 cache，
   ISA+树 hash 键控一份种子全网通用）→ `ci/cache_import.sh`（冷容器
   灌入）；共享盘通道见 bootstrap §4d。配方产物随种子旅行，坏种无害
   （loader 自动回退重编）。
2. **段窗缩放**：`HCU_L1_TIMEOUT_SCALE=<n>` 整体放大全部段窗（gate
   新增，nmz 默认 1 不动；慢盒 bw47 实测 5-10x import 面，配 3）。
3. **终局=JIT vendor 化**（R-19）：sgl_kernel JIT 35 模块提需求给
   aiter/DTK 维护方预编译随 wheel 发货；aiter wheel 已实证该态可达
   （零编译 import 秒级），到位后 CI 不再承担任何预编译时间，
   known-fail 预算线 JIT 族归零重锚。

### 慢段可观测性：JIT 逐颗进度行 + gate 段心跳（2026-10-20）

冷跑的"一小时静止"从日志可辨（用户报告：编译感觉像卡死/死循环，报错
也不及时可见）。三层，全部行缓冲实时落盘：

1. **JIT 逐颗进度行**：`hcu_adapter/jit_build_log.py` 包上游
   `ninja.build`（.21/.22 两树同位），每颗**真实**编译（缓存命中不进）
   向 stderr+journal 各出一行：`HCU JIT: compiling|built|FAILED <模块>
   ...`——FAILED 后调用侧 retry 会再记一对，retry 旋死 >2 对/模块即
   可数；`HCU_JIT_PROGRESS_LOG` 期刊默认 `/tmp/hcu_jit_progress.log`，
   O_APPEND 直写免疫 pytest fd-capture 与块缓冲（env-vars.md 登记）。
2. **gate 段心跳**：`run_seg`/l15_mech 每段挂后台心跳，60s 一行
   `L1 heartbeat [<段>]: elapsed=<n>s last=<journal 末行>`——journal
   持续推进=在编译，冻结而 elapsed 增长=楔死（bw47 指纹形态），不必
   等段超时才知死活；段 FAIL 时附 journal 尾 3 行。
3. **pytest 行缓冲**：gate 全程 `PYTHONUNBUFFERED=1`，`tail -f
   /tmp/l1_<段>.log` 可见逐测进度点（原块缓冲=整段黑箱的另一根）。

哨兵 `tests/adapter/test_jit_build_log.py`（纯 python，无 GPU/无 sglang：
成功/失败/幂等/期刊开关四钉）；sitecustomize 装配位在 jit 家族
区块尾（序列测试契约：platform_seam 后、每桥 try 包裹）。

## MR 流（怎么"快速自动测试"）

```
提 MR ──> 托管平台 CI 跑 L0（秒级，必跑）
      └─> L1 在 HCU 容器侧执行（CI keeper 触发或定时轮询 MR head sha；
            fetch 到独立 clone/worktree，绝不碰在役的 /root/hcu_t2；
            无空闲卡 -> 状态=queued，下轮重试）
            └─ ✅/❌ + 日志尾部回帖 MR
```

### 启用步骤

1. **L0（云端，无密钥）**：托管平台 CI 上挂 `python3 ci/l0_gate.py`
   （秒级、零依赖；流水线配置随托管平台维护，不入仓强绑定）。
2. **L1（容器侧）**：
   ```bash
   # 仓库位置是部署配置不是代码（迁仓只改这里）：
   mkdir -p ~/hcu_ci
   # 令牌只放这里（绝不进仓库/git 配置）：
   echo -n <远端访问令牌> > ~/.hcu_ci_token && chmod 600 ~/.hcu_ci_token
   # 手动跑一轮全门（自动化触发器随托管平台重接）：
   bash ci/l1_gpu_gate.sh
   ```
   GPU 礼让：l1 脚本只在有卡 VRAM<5% 时启动，否则排队重试——不会踩同事服务。

### 状态与排错

- CI keeper 状态记在 `~/hcu_ci/`（sha/status/rc）；清掉即全部重测。
- L1 各段日志在容器 `/tmp/l1_<段名>.log`。
- 每分钟 heartbeat 同步新增的完整日志行。`kernels` 使用逐用例名称输出，
  单个用例执行超过 120 秒时由 pytest faulthandler 输出线程栈；该诊断
  不改变用例、断言或分段超时预算，完整日志仍由 CI artifact 保存。
- L1 测试本身不写远端——无令牌只影响回帖能力。

### FP8 Linear graph 捕获超时（2026-11-12）

gfx938、DTK 26.10、Torch 2.13.0 的 MR CI 在
`test_quantized_linear_chain[1-fp8]` 停滞。现场栈指向
`apply_fp8_linear → _apply_fallback_scaled_mm → torch._scaled_mm`，
位于 `replay_three` 的 graph 捕获体内；eager 和预热已完成。
隔离进程对照保持原输入、数学和断言，仅改变预热 stream：默认 stream
预热后换 stream 捕获，hipBLASLt 报 error 900（`operation not permitted
when stream is capturing`）并阻塞；在实际捕获 stream 预热后，原用例及
三轮变输入 replay 通过。因此 helper 显式创建同一 stream 用于预热和
捕获，并先等待输入所在 stream；不修改 FP8 量化或生产 GEMM 分发。
对照日志见 [CI run 43194609535](https://github.com/HYGON-AI/adapter-das/actions/runs/43194609535/job/131103153076)。
修正后的两次同 stream 预热在
[CI run 43196120630](https://github.com/HYGON-AI/adapter-das/actions/runs/43196120630/job/131108225814)
通过 INT8、FP8、CT-FP8 × 1/17/33 token 的全部 9 个 Linear 节点，
每个节点保留三轮变输入 replay 和原精度断言；其余失败不计为已修复。
同轮定向段在 122.17 秒完成，完整结果是 **9 passed / 4 failed**：
三个 compression 节点均在检查社区原测试文件时失败，wheel 安装位置下
缺少 `test/registered/attention/unittests/dsv4/test_dsv41_fused_compress.py`，
尚未执行压缩算子；INT8 MoE `[33-2]` 则在变输入 replay 比较中出现
1/4224 个元素超差，最大绝对差 0.0224609375（原 `atol=0.02`）。
现场记录其分发进入 Aiter 的未调优 `solution_type=triton`，不能将该失败
解释为原 Q 拼接内核错误，也不能通过放宽精度或跳过原测试消除。
在同镜像的
[CI run 43199988553](https://github.com/HYGON-AI/adapter-das/actions/runs/43199988553/job/131121528672)
中，仅设已有 `HCU_FUSED_MOE_IMPL=triton` 关闭 Aiter 桥，原 INT8 MoE
`[33-2]` 用例及三轮变输入 replay 在 39.63 秒通过。实际安装的
`aiter/moe.py` SHA256 为
`975eaecbdb6f9934695ad785bef97535e2e9b364c5f6d8e850a2f99f3715f147`；
其 `get_aiter_moe_config` 在所有调优候选缺失后，对默认未调优 Triton
配置仍返回 `True`，INT8 小形状和 GLM FP8 形状均现场复现。
现有桥仅检查 status，因而接管了本应保留社区路径的调用；这同时解释
`_test_aiter_moe_gate` 的 `B1-should-fallback` 失败。此轮仅定位该分发
合同差异，未修改生产 MoE 算法、精度或全局配置，也未将 CI 记为全绿。

随后修正 `hcu_adapter.aiter_moe` 的配置准入：同时检查 status 和
`solution_type`，只接管已有的 `asm` / `moe_c` 路径；Triton（包括
默认未调优配置）、未知实现或配置缺失均返回 `None`，由原 SGLang
`fused_experts` 执行。显式 `HCU_FUSED_MOE_IMPL=aiter` 同样保留准入
限制，原 ASM/moe_c 的权重布局、量化、scale、激活与归约参数透传不变。
该修改不改算子数学或测试容差，复用现有 INT8 MoE 三个参数节点及
`_test_aiter_moe_gate.py` 在 GitHub GPU CI 验证；压缩测试源码缺失
属于独立问题。

## 测试怎么归层（给提 MR 的人）

| 你的改动 | 必须过 | 放哪 |
|---|---|---|
| 纯 python/文档/配置 | L0 | 自动 |
| 内核/数值/桥接（sgl_kernel/**） | L0+L1 | kernels 单测进 `tests/kernels/`，门禁脚本进 `tests/tools/_test_*.py`（脚本须无服务依赖、退出码即结论） |
| 启动行为/模型精度 | L0+L1+L2 | probe 进 `tests/tools/`，配方进 cookbook |

新增 L1 门禁：把脚本加进 `ci/l1_gpu_gate.sh` 的 GATES 列表即入 CI。
新增环境变量：`hcu_env.py::REGISTRY` + `docs/env-vars.md` 行——**L0 会强制
这对成对出现**（漏文档直接 RED），catalog 引用不存在的变量同样 RED。
桥/plugin 治理规则（glue-numerics / text-patch / registry-ops）的语义见
[governance.md](governance.md)；运行时归因用 `HCU_ADAPTER_DUMP`（JSON：
每算子活跃实现+机制+env 生效值），集成问题的配置级二分以它为起点。

## 设计取舍备忘

- **L0 刻意零依赖**（不用 pytest/torch）：云端 runner 免装环境、秒级出结果、
  笔记本也能跑 `python ci/l0_gate.py` 当 pre-push 钩子。
- **裸读 os.environ 是软警告不是硬门禁**：存量 27 处（多为 debug 旋钮），
  硬门禁会让存量全红；新增行为级读取请走 `hcu_env.resolve`，逐步清零。
- **vendor wheel 探针 WARN 级**：坏 wheel 是环境事实不是 MR 回归，不应挡合并。
- **watcher 不用 webhook**：容器无公网入口，轮询 API v5 是唯一通路；90s
  间隔对"分钟级反馈"足够。
- **令牌纪律**：远端访问令牌环境变量或 `~/.hcu_ci_token`（600），CI 的
  git fetch 用一次性 askpass 传内存，绝不落盘/进 remote 配置（仓库里出现
  32-hex 令牌会被 L0 secrets 检查打红）。
