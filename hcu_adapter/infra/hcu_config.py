# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Config-file backend selection for the HCU adapter (deployment tier).

The adapter exposes several operators from more than one source (our
triton sgl_kernel, the DTK vendor wheels aiter / lightop, and plain
torch). Which backend serves each operator is a DEPLOYMENT decision and
belongs in a config file -- not in environment variables (user directive
2026-10-12). Env vars remain as a DEBUG-tier override only: an explicitly
set env var still wins over the file, but a correct deployment needs
zero env vars.

Schema (hcu_adapter.yaml, first hit wins in discovery order):

    version: 1
    ops:
      # unset/auto = lightop > aiter > jit > triton (silu and the norm
      # family run lightop > aiter > triton; the sglang activation JIT is
      # excluded, 33-49 s cold ninja build)
      silu_and_mul: lightop     # lightop | aiter | triton | torch
      rms_norm: lightop         # lightop | aiter | triton | torch
      fused_add_rms_norm: lightop  # lightop | triton | torch
      allreduce: aiter          # aiter | nccl (custom AR retired 2026-10-19)
      paged_mqa_logits: triton   # triton (auto landing, R-13 #4) | emu | vendor

Discovery: $HCU_CONFIG > ./hcu_adapter.{yaml,yml,json} >
<adapter root>/hcu_adapter.{yaml,yml,json}. No file -> pure legacy
behavior (env > auto > default); the file is optional but once present
it must be valid: unknown ops, unknown backends, or selecting a backend
whose status is "planned" or "broken" fail LOUDLY at load (typo guard --
a silent fallback to defaults would hide exactly the mistake the user
made).

BACKEND_CATALOG is the single source of truth for what can be selected;
the interactive wizard (tools/hcu_config_wizard.py) and the future web
UI both render from it. status:
    production  default, fully gated
    validated   passed all gates, opt-in (or per-wheel auto rule)
    candidate   wired, awaiting its gate matrix
    experimental  opt-in, outside the gate matrix -- selectable, never
                  auto-picked
    broken      once shipped, now convicted of corruption -- selecting
                raises at config load (env override still possible for
                A/B triage)
    retired     exited runtime routing (governance 3b-9, e.g. emu/torch
                tiers) -- selecting raises at config load; the emu files
                remain as development-time parity tools only
    planned     catalogued for the future UI, NOT wired -- selecting
                raises at config load
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..ops.deepinfer_catalog import BACKEND_CATALOG as _DEEPINFER_CATALOG


class HcuConfigError(RuntimeError):
    """Raised for any invalid config file; message is user-facing."""


# -- catalog ----------------------------------------------------------------
# var        registry variable the op maps onto (None = no runtime switch yet)
# vars       compound ops: backend -> {registry var: value}
# backends   selectable backend -> {status, note}

BACKEND_CATALOG = {
    "sglang_qwen4_parsers": {
        "var": None,
        "summary": "Qwen4 reasoning and tool parsing on legacy SGLang",
        "backends": {
            "qwen4-compat": {
                "status": "candidate",
                "note": "Qwen4 auto and delimiter retention",
            },
        },
    },
    "small_copy": {
        "var": None,
        "summary": "Upstream batched buffer copy with dynamic tuple arguments",
        "backends": {
            "standard-jit": {
                "status": "candidate",
                "note": "HCU FastJIT tuple-cache corruption reproduced across batch sizes; retain upstream kernel with standard Triton JIT",
                "implementation": "hcu_adapter.features.jit.small_copy_jit",
            },
        },
    },
    "vllm_hy4_pcp_profile": {
        "var": None,
        "summary": "Core HY4 MRV2 rank-local PCP memory profile bound",
        "backends": {
            "native": {"status": "candidate", "note": "Eager TP1/PCP>1/DCP1 only; keeps scheduler/runtime budgets; model/performance qualification pending"},
        },
    },
    "vllm_hy4_sparse_indexer": {
        "var": None,
        "summary": "Core HY4 PCP FP8 indexer with bounded native scoring ABI glue",
        "backends": {
            "native": {"status": "candidate", "note": "Core PCP/cache/top-k; gfx938 LightOp FP8 prefill with AITER fallback and native NORMAL paged decode; model/performance qualification pending"},
        },
    },
    "vllm_inverse_rope": {
        "var": None,
        "summary": "Plugin HCU inverse GPT-J RoPE on V41 PCP BF16 attention output",
        "backends": {
            "stock": {"status": "candidate", "note": "Original Core inverse RoPE"},
            "hcu": {"status": "candidate", "note": "Default on eligible gfx938 native eager V4.1 PCP; 64-dimension tail"},
        },
    },
    "hook_alias_propagation": {
        "var": None,
        "vars": {
            "fast": {
                "HCU_HOOK_ALIAS_FAST": "1"
            },
            "stock": {
                "HCU_HOOK_ALIAS_FAST": "0"
            }
        },
        "summary": "SGLang from-import alias propagation",
        "backends": {
            "fast": {
                "status": "production",
                "note": "CPython CPU identity scan behind the known source fingerprint; falls back to stock when unsupported"
            },
            "stock": {
                "status": "validated",
                "note": "Official full namespace scan; rollback path"
            }
        }
    },
    "cuda_graph": {
        "var": None,
        "summary": "HIP driver guard for breakable prefill graph capture",
        "backends": {
            "prefill-bcg-driver-truth": {
                "status": "candidate",
                "note": "Preserves prefill graphs and queries stream state through HIP; "
                        "HCU_DISABLE_OPS=prefill_graph_driver leaves the current binding unchanged. "
                        "Registration/dispatch contracts covered; model qualification "
                        "and hardware-specific graph support remain separate.",
            },
        },
    },
    "vllm_sparse_flashmla": {
        "var": None,
        "summary": "Core D576 sparse FlashMLA with DTK vendor ABI and attention sinks",
        "backends": {
            "native": {"status": "candidate", "note": "Explicit FLASHMLA_SPARSE; native metadata/PCP/cache; eager HY4 PCP bounds Q/output workspace locally while keeping global KV gather capacity; DCP excluded; whole-model qualification pending"},
        },
    },
    "vllm_flashmla_decode": {
        "var": "HCU_VLLM_FLASHMLA_DECODE",
        "summary": "vLLM 0.33 V4.1 native packed-FP8 sparse decode without BF16 KV gather",
        "backends": {
            "stock": {"status": "candidate", "note": "Explicit stock fallback: original decode global, metadata and backend selection"},
            "native": {"status": "candidate", "note": "Default gfx938 D512 OCP 584-byte cache; fresh per-call native plan; original MXFP8 epilogue; GPU/Graph/model/performance pending"},
        },
    },
    "vllm_flashmla_prefill": {
        "var": "HCU_VLLM_FLASHMLA_PREFILL",
        "summary": "vLLM 0.33 V4.1 gathered-BF16 sparse prefill via native FlashMLA",
        "backends": {
            "stock": {"status": "candidate", "note": "Explicit stock fallback: unchanged official ROCm dispatch"},
            "native": {"status": "candidate", "note": "Default gfx936/gfx938 D512 BF16 dense-index prefill; DTK FlashMLA, no FP32 API; device/model/performance gates pending"},
        },
    },
    "vllm_fp4_indexer": {
        "var": "HCU_VLLM_FP4_INDEXER_IMPL",
        "summary": "V41 LightOp FP4 indexer with variable allocator pages",
        "backends": {
            "stock": {"status": "candidate", "note": "Explicit stock fallback: existing FP8 behavior"},
            "lightop": {"status": "candidate", "note": "Eligible V4.1 auto defaults to MXFP4 when the indexer and packer Plugin owners are healthy. Explicit FP8 and stock remain selectable. PCP1 eager/PIECEWISE and constrained eager PCP8 TP1/DP1/EP/HT without speculation; bounded query scores and transient profile budget with ratio-specific decode staging; rebased model validation pending"},
        },
    },
    "vllm_fp4_packer": {
        "var": "HCU_VLLM_FP4_PACKER_IMPL",
        "summary": "Plugin-owned vLLM 0.33 E2M1 arithmetic lowering",
        "backends": {
            "stock": {"status": "candidate", "note": "Explicit stock fallback: audited upstream bindings; no lowering installed"},
            "triton": {"status": "candidate", "note": "Default: gfx938 Plugin packer; CPU contracts only; native, Graph and model gates pending"},
        },
    },
    "vllm_dsv41_channel_fp8": {
        "var": "HCU_VLLM_DSV41_CHANNEL_FP8_IMPL",
        "summary": "vLLM 0.33 V4.1 channel-wise FP8 config via the public quantization API",
        "backends": {
            "stock": {"status": "candidate", "note": "Do not register the distinct config; upstream FP8/CT selection is untouched"},
            "native": {"status": "candidate", "note": "Register hcu_dsv41_channel_fp8 without replacing FP8/CT/oracle owners; checkpoint loading and GPU gates pending"},
        },
    },
    "vllm_ct_w4a8": {
        "var": "HCU_VLLM_CT_W4A8_IMPL",
        "summary": "vLLM 0.33 V4.1 compressed-tensors W4A8 config via the public quantization API",
        "backends": {
            "stock": {"status": "candidate", "note": "Do not register the distinct config; native CT remains the owner"},
            "native": {"status": "candidate", "note": "Register hcu_dsv41_ct_w4a8; HCU MoE execution stays plugin-private; model/GPU gates pending"},
        },
    },
    "vllm_pcp": {
        "var": "HCU_VLLM_PCP_IMPL",
        "summary": "vLLM 0.33 V4.1 PCP attention owned by the adapter kernel module",
        "backends": {
            "stock": {"status": "candidate", "note": "Default: adapter builds no PCP classes; the plugin keeps its native path"},
            "native": {"status": "candidate", "note": "Adapter-owned V41 PCP backends/indexer/attention; plugin injects the FP8 reference scorer and publishes the model; eager PCP2+ only, real-device gates pending"},
        },
    },
    "vllm_pcp_q_rope": {
        "var": None,
        "summary": "vLLM V4.1 PCP prefill Q-only RoPE",
        "backends": {
            "stock": {"status": "candidate", "note": "Upstream fused query preparation"},
            "hcu": {"status": "candidate", "note": "Default on eligible gfx938 native eager V4.1 PCP prefill; in-place GPT-J RoPE"},
        },
    },
    "vllm_dsv41_pcp_compat": {
        "var": None,
        "summary": "vLLM V4.1 compatibility for the opt-in PCP extension",
        "backends": {"scoped": {"status": "candidate",
            "note": "FP8 SHUFFLE scoring, delayed mHC and empty CT linear on the owned eager model."}},
    },

    "mamba_state_scatter": {
        "var": None,
        "summary": "SGLang Mamba verify-state copy launch geometry",
        "backends": {
            "triton": {
                "status": "candidate",
                "note": "gfx936/gfx938 FP32 entries >=1024: flatten request/block grid, "
                        "retain source-row mapping and upstream validation. "
                        "gfx938 bitwise/Graph/spawn and TP2 MTP checked; see docs for scope. "
                        "Other contracts keep stock. Startup fallback: "
                        "HCU_DISABLE_OPS=mamba_state_scatter.",
            },
        },
    },

    "qsa_prefill": {
        "var": None, "summary": "QSA sparse prefill launch geometry on HCU",
        "backends": {"triton": {"status": "candidate", "note": "gfx936 uses 64/1 through 64 rows and 32/2 above to fit the 64 KiB LDS budget; conservative for all head dimensions."}},
    },
    "qsa_mqa": {
        "var": None, "summary": "QSA indexer MQA on HCU",
        "backends": {
            "boltops": {"status": "candidate", "note": "gfx936 BF16 QSA indexer with four 128-wide query heads; ragged prefill and paged decode. HCU_DISABLE_OPS=qsa_mqa selects the Torch reference."},
            "torch": {"status": "candidate", "note": "Official Torch reference for unsupported geometry or disabled BoltOPs; in-tree HIP TileLang remains disabled."},
        },
    },
    "qsa_scatter": {
        "var": None,
        "summary": "QSA state and compressed-key row stores on HCU",
        "backends": {"triton": {"status": "candidate", "note": "No host sync; duplicate destination zero is a reserved dump slot"}},
    },
    "mapped_host_view": {
        "var": None,
        "summary": "DTK mapped CPU allocation exposed as a device tensor",
        "backends": {"dtk": {"status": "candidate", "note": "INT8/BF16/FP8 live-ID Graph replay passed on gfx936; caller retains host allocation"}},
    },
    "vllm_hisparse": {
        "var": None,
        "summary": "Explicit Core033 target-only HiSparse native HIP cache ops",
        "backends": {"cpp": {"status": "candidate", "note": "Precompiled explicit load only; no import-time JIT. Wave-independent metadata, mapped pinned host alias. CPU compile/contracts are not GPU, Graph, DFly or model qualification."}},
    },
    "vllm_paged_mqa_logits": {
        "var": None,
        "summary": "vLLM/plugin non-MX FP8 paged MQA with FP32 page-tail scales",
        "backends": {
            "aiter": {"status": "candidate", "note": "Default HCU AITER Opus page64 provider on gfx936/gfx938; page-stride capable AITER builds accept pitched page64 caches on gfx938; older builds or unavailable APIs use the existing Triton provider. FP32 owned zero-masked output; explicit emu/triton overrides supported."},
            "emu": {"status": "candidate", "note": "Explicit HCU page64/D128 next_n=1 provider; FP32 logits and folded Q scales. CPU and gfx938 eager/Graph contracts covered; serving/wheel/throughput gates pending. Startup kill switch refuses, never selects CUDA."},
            "triton": {"status": "candidate", "note": "Opt-in existing official vLLM Triton page64/D128 H32/H64 launcher; zero-masked independent FP32 output. Explicit ops config; Torch fallback for CPU/unsupported strides or heads. HCU model and changing-input Graph gates required."},
        },
    },
    "vllm_aiter_ep_ipc": {
        "var": None,
        "summary": "vLLM 0.33 HCU AITER EP4 masks and raw IPC admission",
        "backends": {
            "native": {"status": "candidate", "note": "gfx938 EP4 via das_hcu_aiter_ep4. Strict IPC is optional. Device requalification pending."},
        },
    },
    "vllm_sparse_indexer": {
        "var": "HCU_VLLM_SPARSE_INDEXER_IMPL",
        "summary": "vLLM 0.33 C4 sparse indexer through public OOT and official helpers",
        "backends": {
            "stock": {"status": "candidate", "note": "Default upstream dispatch; gfx936 architecture guard remains"},
            "native": {"status": "candidate", "note": "Opt-in gfx936 C4 H64/D128/top512; official logits/top-k, public padded metadata; integration gates pending"},
        },
    },
    "vllm_mhc": {
        "var": "HCU_VLLM_MHC_IMPL",
        "summary": "vLLM 0.33 mHC via public OOT; AITER project with TileLang stage2 by default",
        "backends": {
            "stock": {"status": "candidate", "note": "No longer the adapter default; explicit opt-out to the upstream path, diagnostic rollback, known gfx936 pre/fused failures"},
            "torch": {"status": "candidate", "note": "Opt-in gfx936/gfx938 official pre/post and public IR RMS; post/head unchanged; independent model gates remain candidate"},
            "aiter": {"status": "candidate", "note": "Default gfx936/gfx938 AITER project plus TileLang pre_big_fuse stage2 through public OOT; missing TileLang uses official Torch rather than legacy big_fuse; gfx938 W4A8 eager operator parity and HumanEval 160/164 passed; Graph and other models pending"},
        },
    },
    "vllm_scaled_mm": {
        "var": None,
        "summary": "vLLM native FP8/INT8 Linear execution through LightOp with official Triton fallback",
        "backends": {
            "auto": {"status": "candidate", "note": "LightOp when installed: INT8 gfx936/gfx938, E4M3FN gfx938; metadata fallback to official Triton; model/performance gates pending"},
            "lightop": {"status": "candidate", "note": "Require LightOp wheel; native quantization/loading and asymmetric INT8 correction preserved; unsupported contracts use Triton"},
            "triton": {"status": "validated", "note": "Preserve official providers without execution rebinding; diagnostic startup rollback"},
        },
    },
    "vllm_minimax_prefill": {
        "var": None,
        "summary": "MiniMax PCP8 native-MSA prefill and static-selector fusion (Plugin provider)",
        "backends": {
            "triton": {"status": "candidate", "note": "Default in the admitted MiniMax path: fused cache/Q/local-pages, stream-owned scratch, metadata reuse, device scale guard and dynamic selector; full model quality remains separate"},
            "stock": {"status": "candidate", "note": "Explicit startup comparison: preserve unfused prefill and original static selector"},
        },
    },
    "vllm_tokenizer_aliases": {
        "var": None,
        "summary": "Preserve upstream tokenizer selection for the Hygon DeepSeek 70B W8A8 mirror",
        "backends": {
            "upstream-checkpoint-aliases": {
                "status": "candidate",
                "note": "Transformers 5.16.1 to 5.20.x checkpoint allowlist and config-reader provenance; AutoTokenizer, Core and checkpoint unchanged; full model gates pending",
            },
        },
    },
    "vllm_minimax_m3_sparse_decode": {
        "var": None, "summary": "M3 HCU one-stage sparse decode launch",
        "backends": {"native-one-stage": {"status": "candidate",
            "note": "Core math retained; exact AST; GPU numeric/Graph/model gates pending."}},
    },
    "vllm_minimax_qknorm_abi": {
        "var": None,
        "summary": "vLLM MiniMax fused qknorm native ABI compatibility",
        "backends": {
            "native-25": {"status": "candidate",
                "note": "Exact audited wrapper and old native schema only; write_qkv=True, "
                        "aliases preserved. False or drift refused; GPU model/graph gates pending."},
        },
    },
    "vllm_fp8_linear": {
        "var": None,
        "summary": "vLLM official dense FP8 fallback via public linear registration",
        "backends": {
            "official-triton": {"status": "validated",
                "note": "gfx936 and gfx938: official TritonFP8ScaledMMLinearKernel last priority; "
                        "nonunit tensor/token/channel scales, BF16/FP16 bias and changed-input Graph; "
                        "native support checks remain unchanged. "
                        "Disable with VLLM_DISABLED_KERNELS=TritonFP8ScaledMMLinearKernel."},
        },
    },
    "vllm_allreduce": {
        "vars": {"official-aiter": {"HCU_AITER_AR": "1"},
                 "official-fallback": {"HCU_AITER_AR": "0"}},
        "summary": "vLLM official AR constructor compatibility; separate from historical SGLang AR",
        "backends": {
            "official-aiter": {"status": "candidate", "note": "HCU ABI/copy-in/limits only; CPU contracts, no new HCU/Graph/model validation; fused registration != fusion-pass admission"},
            "official-fallback": {"status": "candidate", "note": "AITER dispatch OFF; preserves official fallback order, not a pure RCCL assertion"},
        },
    },
    "vllm_allreduce_admission": {
        "var": None, "summary": "vLLM AR-only gate compatibility; global AITER and real architecture unchanged",
        "backends": {"official-aiter-gate": {"status": "candidate", "note": "Existing HCU kill/resolver policy; available != selected; official fusion pass remains globally gated"}},
    },
    "sglang_grouped_topk": {
        "var": None,
        "summary": "SGLang biased single-group MoE routing",
        "backends": {
            "torch": {"status": "validated", "note": "Default current upstream dispatch"},
            "triton": {
                "status": "candidate",
                "note": "Opt-in upstream fused router for FP32 288-expert top8 "
                        "single-group prefill M>=32; preserves renormalize epsilon and "
                        "fallback. Full-model validation pending.",
            },
        },
    },
    "int8_scaled_mm": {
        "var": None,
        "summary": "SGLang symmetric per-token/per-channel INT8 dense GEMM",
        "backends": {
            "triton": {"status": "validated", "note": "Default stride-aware INT32 accumulation with FP32 scales and optional bias"},
            "lightop": {"status": "candidate", "note": "Opt-in BF16 prefill M>=32, K multiple128, N multiple64, column-major weight, no bias; other cases retain Triton. Full-model validation pending."},
            "hipblaslt": {
                "status": "candidate",
                "note": "Opt-in LightOp hipBLASLt for bias-free GEMM; biased calls retain Triton.",
            },
        },
    },
    "hicache_mla_transfer": {
        "var": None,
        "summary": "MLA HiCache byte transfers through device pointer tables and pinned host memory",
        "backends": {
            "cpp": {"status": "candidate", "note": "Native AOT kvcacheio transfer.cu (upstream sgl-kernel) for layer-first and page-first MLA transfers"},
            "triton": {"status": "candidate", "note": "Legacy byte-addressed Triton path retained in kvcacheio_triton.py"},
        },
    },
    "dsa_short_topk": {
        "var": "HCU_DSA_ORDERED_SHORT_TOPK",
        "vars": {"ordered": {"HCU_DSA_ORDERED_SHORT_TOPK": "1"}},
        "summary": "Deterministic KPool indexing and logical-order DSA selection",
        "backends": {
            "ordered": {"status": "candidate",
                        "note": "Earlier ties, logical output order"},
        },
    },
    "dsa_kpool_topk": {
        "var": "HCU_DSA_ORDERED_SHORT_TOPK",
        "vars": {"ordered": {"HCU_DSA_ORDERED_SHORT_TOPK": "1"}},
        "summary": "Deterministic KPool group selection and token mapping",
        "backends": {
            "ordered": {"status": "candidate", "note": "IEEE-754 bit order, then position"},
        },
    },
    "mhc_pre": {
        "var": "HCU_TILELANG_MHC",
        "vars": {"wave64": {"HCU_TILELANG_MHC": "1"}},
        "summary": "SGLang TileLang mHC pre with fixed split-K",
        "backends": {
            "wave64": {"status": "candidate", "note": "TileLang or fixed paths on HIP"},
        },
    },
    "mhc_post": {
        "var": "HCU_TILELANG_MHC",
        "vars": {"wave64": {"HCU_TILELANG_MHC": "1"}},
        "summary": "SGLang TileLang mHC post",
        "backends": {
            "wave64": {"status": "candidate", "note": "TileLang or fixed paths on HIP"},
        },
    },
    "hc_split_sinkhorn": {
        "var": "HCU_TILELANG_MHC",
        "vars": {"wave64": {"HCU_TILELANG_MHC": "1"}},
        "summary": "SGLang TileLang mHC split and Sinkhorn",
        "backends": {
            "wave64": {"status": "candidate", "note": "TileLang or fixed paths on HIP"},
        },
    },
    "sglang_mla_sparse": {
        "var": None,
        "summary": "SGLang BF16 NoPE sparse MLA interface",
        "backends": {
            "emu": {"status": "candidate", "note": "Explicit Torch compatibility implementation"},
            "dtk": {"status": "candidate", "note": "Opt-in H1-64 D512 topk2048-2112 native FlashMLA; unsupported shapes retain emulation; full model validation pending"},
        },
    },
    "sglang_mla_fp8": {
        "var": None,
        "summary": "SGLang V32_NO_ROPE packed E4M3 sparse MLA decode",
        "backends": {
            "emu": {"status": "candidate",
                    "note": "SGLang-only 528-byte rows; FP32 attention; model validation pending"},
        },
    },
    "silu_and_mul": {
        "var": "HCU_SILU_MUL_IMPL",
        "summary": "gated activation out = silu(x[:,:d]) * x[:,d:]",
        "backends": {
            "triton": {"status": "production",
                       "note": "auto ladder fallback (lightop > aiter > "
                               "triton); fp32 accumulate. JIT is excluded "
                               "from this op's ladder: 33-49 s cold ninja "
                               "build (PR #96)"},
            "lightop": {"status": "validated",
                        "note": "auto first when lightop imports; "
                                "lightop.fuse_silu_and_mul "
                                "(input, output, mask_m, expect_m)"},
            "aiter": {"status": "candidate",
                      "note": "real wheel aiter.silu_and_mul(out, input, "
                              "limit=0.0) only — the adapter's aiter stub "
                              "delegates back here and is skipped"},
            "torch": {"status": "retired",
                      "note": "governance 3b-9 (2026-11-19): emu/torch "
                              "exit runtime routing; explicit request is "
                              "a resolution error; CPU-tensor contract "
                              "tests still compute torch math directly"},
        },
    },
    "rms_norm": {
        "var": "HCU_RMS_NORM_IMPL",
        "summary": "RMSNorm (plain); the fused-add family is its own op below",
        "backends": {
            "triton": {"status": "production",
                       "note": "auto ladder fallback (lightop > aiter > "
                               "triton); also the dtype fallback when "
                               "lightop/aiter cannot serve the call"},
            "aiter": {"status": "candidate",
                      "note": "auto second; aiter.rmsnorm_forward(x,w,eps,"
                              "training) -> (out, ..); plain bf16/fp16 "
                              "rmsnorm only"},
            "lightop": {"status": "candidate",
                        "note": "auto first when lightop imports; Public "
                                "BF16 plain RMSNorm; other dtypes/Gemma use "
                                "the lower tiers"},
            "torch": {"status": "retired",
                      "note": "reference path"},
        },
    },
    "fused_add_rms_norm": {
        "var": "HCU_FUSED_ADD_RMS_IMPL",
        "summary": "residual += input; input = rmsnorm(residual)*w, in-place",
        "backends": {
            "triton": {"status": "production",
                       "note": "auto ladder fallback (lightop > triton; "
                               "aiter exports no fused-add face); also the "
                               "dtype fallback"},
            "lightop": {"status": "validated",
                        "note": "auto first (2026-11 tier order) for "
                                "bf16/fp16; lightop.fused_add_rms_norm(x, "
                                "residual, w, eps, limit=-1) in-place; gemma "
                                "variant gemma_fused_add_rmsnorm; parity + "
                                "cuda-graph replay passed 2026-11-03 "
                                "(dtk2610/BW200, py3.10 wheel has both fns "
                                "too); perf 0.76x vs triton @4096x7168 bf16 "
                                "(standby: HCU_FUSED_ADD_RMS_IMPL=triton); "
                                "one-strike fallback on a raise"},
            "torch": {"status": "retired",
                      "note": "reference path"},
        },
    },
    "allreduce": {
        "vars": {
            "aiter": {"HCU_AITER_AR": "1"},
            "nccl": {"HCU_AITER_AR": "0"},
        },
        "summary": "TP all-reduce (+fused AR+RMSNorm seam, HCU_AR_NORM_IMPL)",
        "backends": {
            "aiter": {"status": "production",
                      "note": "aiter.dist GraphSafe; 15/15 graph replay; "
                              "1/40 skip-think in the R-01 verdict arms — "
                              "the default landing spot. 2026-10-19 final "
                              "stress on image sf_b075-20261018-0048 "
                              "(aiter 2610171925): 4-rank AND 8-rank "
                              "15/15 PASS (eager gold + NCCL sanity + "
                              "graph capture with 4 fresh-input replays "
                              "per size/dtype), latency on par with "
                              "NCCL (88 vs 69us small msgs, 0.93-0.95x "
                              "at 1-16MB). The homegrown custom AR was "
                              "RETIRED the same day (user decision): the "
                              "R-13#1 fix is moot and the broken kernel "
                              "is useless as a numerics reference. "
                              "R-09① fused AR+RMSNorm seam (2026-10-19, "
                              "ar_norm_aiter 桥 v2, HCU_AR_NORM_IMPL auto): "
                              "arm=apply_flashinfer_allreduce_fusion 三副本"
                              "重绑（上游候选门要 SGLANG_USE_AITER 或 "
                              "sm90/100，HIP 恒关——不开全局门的外科开法）"
                              "+dispatch=flashinfer 入口→GroupCoordinator."
                              "fused_allreduce_rmsnorm→custom_fused_ar_rms；"
                              "8rank 探针 fp64 真值 1ulp/0ulp（优于 rccl "
                              "3-8ulp）、vs customAR+norm 1.38-2.11×、图回"
                              "放精确；tp8 serving 实证介入（图捕获期起服、"
                              "216 次 0 失败、输出正常）；dp-attention 恒退 "
                              "stock（arm 层即拒）"},
            "nccl": {"status": "production",
                     "note": "fallback (HCU_AITER_AR=0); graph-correct"},
        },
    },
    "kda_prefill": {
        "vars": {"fork": {"HCU_KDA_PREFILL_IMPL": "fork"},
                 "emu": {"HCU_KDA_PREFILL_IMPL": "emu"},
                 "stock": {"HCU_KDA_PREFILL_IMPL": "stock"}},
        "summary": "KDA (gated delta) prefill chunked kernel",
        "backends": {
            "fork": {"status": "production",
                     "note": "vendored sglang-das hcu chunk_kda triton — "
                             "DEFAULT on hip since 2026-10-18. Parity cos "
                             "0.99999 vs emu at serving shapes, 473-1009x "
                             "faster (0.88 vs 414 ms @T=2048). The 10-16 "
                             "'fork flips Berlin' serving gate was "
                             "re-attributed to the custom-AR store-ordering "
                             "bug (160-arm A/B: custom 60/100 vs non-custom "
                             "1/60); clean-route re-verification 2026-10-18 "
                             "(post host GPU reset): bothfork anchors 4/4 + "
                             "marathon 0/20 + long-ctx 4972 tok correct."},
            "emu": {"status": "production",
                    "note": "sequential torch emulation — correct opt-out "
                            "(HCU_KDA_PREFILL_IMPL=emu), 473-1009x slower"},
            "stock": {"status": "broken",
                      "note": "v0.5.21 stock triton mis-compiles on gfx938 "
                              "(int64 scalar-load div-4 family)"},
        },
    },
    "conv1d": {
        "vars": {"fork": {"HCU_CONV1D_IMPL": "fork"},
                 "emu": {"HCU_CONV1D_IMPL": "emu"},
                 "stock": {"HCU_CONV1D_IMPL": "stock"}},
        "summary": "causal conv1d fn + decode update",
        "backends": {
            "fork": {"status": "production",
                     "note": "vendored hcu conv1d triton — DEFAULT on hip "
                             "since 2026-10-18. fn cos 0.999996/16.4x, "
                             "update cos 0.999997/4.3x vs emu; conv-state "
                             "bit-exact. Polluted-era 'conv1d flips "
                             "9-10/20' observation voided (KFD bad-state "
                             "data); clean re-verification 2026-10-18: "
                             "conv-only arm marathon 0/20 + Tokyo + "
                             "long-ctx correct."},
            "emu": {"status": "production",
                    "note": "torch emulation — correct opt-out "
                            "(HCU_CONV1D_IMPL=emu)"},
            "stock": {"status": "broken",
                      "note": "red gates kernels/test_conv1d_* on gfx938"},
        },
    },
    "paged_mqa_logits": {
        "vars": {"emu": {"HCU_MQA_EMU": "1"},
                 "triton": {"HCU_MQA_LOGITS_IMPL": "triton"},
                 "deepgemm": {"HCU_MQA_LOGITS_IMPL": "vendor"}},
        "summary": "DSA paged MQA logits",
        "backends": {
            "emu": {"status": "candidate",
                    "note": "2026-10-30: restored upstream per-head ReLU before "
                            "weighted reduction; earlier parity shared the same "
                            "missing-ReLU bug. Corrected long-context serving pending. "
                            "torch emulation — opt-out "
                            "(HCU_MQA_LOGITS_IMPL=vec; pre-R-13#4 default)"},
            "triton": {"status": "production",
                       "note": "auto ladder landing tier (lightop is "
                               "explicit-only above it, aiter planned): "
                               "homegrown triton kernel "
                               "(mqa_logits_triton.py, R-02 2026-10-18) — "
                               "effective default since R-13 #4 promotion "
                               "2026-10-18 (HCU_MQA_LOGITS_IMPL=auto "
                               "delegates here; was emu-vec). Reads the "
                               "production "
                               "pool layout (writer census: GLM-5.3 "
                               "IndexerKPool/kpool=4 writes via the kpool "
                               "family + SetKAndS under the forced "
                               "preshuffle gate -> 16-tile interleave k + "
                               "fp32 tail scales; prefill gather reads the "
                               "same order and is consistent). Sibling fix: "
                               "the torch emu's row-level 132-byte split "
                               "misread that page-level layout — decode "
                               "DSA top-k was deterministically wrong in "
                               "production (anchors top-k-insensitive); "
                               "fixed in dsa_mqa_logits_emu.py (interleave-aware "
                               "page-level unpack; row-major arm behind "
                               "HCU_DSA_PRESHUFFLE=0 for the kpool=1/"
                               "fused_store world). Parity: exact vs direct "
                               "math on real-writer pools, both arms (rel "
                               "0.0, top-k full); decode-shape timing "
                               "13.2x over emu-vec (0.19 vs 2.52 ms, N=8 "
               "window 64K). Gate tests/kernels/test_mqa_triton_gfx938.py "
                               "(fixed-emu cross-check included). Serving "
                               "A/B passed 2026-10-18 (zero-env tp4 "
                               "GLM-5.3, validation-host-26 GPU4-7): four gates green, "
                               "marathon 0/20 + Tokyo (unified post-think "
                               "metric), long-ctx 4972 tok correct; decode "
                               "+9% short / +4% long-ctx vs emu-vec arm "
                               "(31.35 vs 34.18 s / 256 tok; 64.6 vs 66.7 "
                               "s). Promoted to production + default flip "
                               "2026-10-18 (R-13 #4); emu-vec stays as the "
                               "opt-out (HCU_MQA_LOGITS_IMPL=vec)."},
            "aiter": {"status": "planned",
                      "note": "probed absent 2026-10-18: the on-box aiter "
                              "wheel ships no paged_mqa_logits API -- "
                              "revisit when the wheel grows one"},
            "lightop": {"status": "planned",
                        "note": "lightop.gemmopt.paged_mqa_logits wired "
                                "through HCU_MQA_LOGITS_IMPL=lightop only "
                                "(explicit A/B); auto skips it until the "
                                "gate lands — an unvalidated kernel that "
                                "does not raise would silently corrupt the "
                                "auto ladder"},
            "deepgemm": {"status": "broken",
                         "note": "deepgemm wheel direct call via "
                                 "mqa_vendor.py bridge. Layout contract "
                                 "RECOVERED 2026-10-18 (window-collapse "
                                 "probes): (P,64,1,132) uint8 pages, k "
                                 "row-major + 64 fp32 scales at page tail "
                                 "(upstream SM90 layout = the kpool=1/"
                                 "fused_store world; the GLM-5.3 kpool=4 "
                                 "pool is 16-tile interleave instead — "
                                 "extra relayout needed for kpool models "
                                 "even with a fixed wheel). Metadata gates "
                                 "passed: q fp8e4m3fn 4D [B,R,H,128], H in "
                                 "{8,16,32,64}, weights fp32 (N,H), "
                                 "lens/bt int32. CONVICTED WHEEL BUG: the "
                                 "gfx938 kernel clamps NEGATIVE fp8 q AND "
                                 "k bytes to 0 (logits == sum w*max(q,0)*"
                                 "max(k,0)*s, exact to 4 decimals) — real "
                                 "signed data yields garbage (rel~3 vs "
                                 "emu). All-positive data matches the emu "
                                 "exactly. Blocked on a DTK kernel fix "
                                 "(deepgemm 2.1.0+dtk2604); env override "
                                 "HCU_MQA_LOGITS_IMPL=vendor stays for "
                                 "triage. Dual-fact watchtower: "
                                 "tests/kernels/test_mqa_vendor_gfx938.py"},
        },
    },
    "rotary_embedding": {
        "var": None,
        "summary": "RoPE NeoX triton in place; GPT-J interleave = torch",
        "backends": {
            "triton": {"status": "production", "note": "no switch needed"},
            "aiter": {"status": "planned",
                      "note": "rope_fwd/cached/thd family"},
            "lightop": {"status": "planned",
                        "note": "rotary_embedding_fuse family"},
        },
    },
    "moe_gate": {
        "var": None,
        "summary": "topk_softmax / topk_sigmoid / moe_fused_gate "
                   "(contract = torch baseline)",
        "backends": {
            "triton": {"status": "production", "note": "no switch needed"},
            "aiter": {"status": "planned",
                      "note": "moe_fused_gate_sqrtsoftplus_v41_hcu / "
                              "biased_grouped_topk"},
            "lightop": {"status": "planned",
                        "note": "fast_topk_transform_* family"},
        },
    },
    "merge_state_v2": {
        "var": None,
        "summary": "LSE-exact merge of two partial attention states "
                   "(MTP verify / cascade)",
        "backends": {
            "triton": {"status": "production",
                       "note": "fp32 FMA, ±inf lse -> -inf; all-masked "
                               "rows -> 0/-inf (FA emu contract; upstream "
                               "CUDA wheel emits NaN there — anchored "
                               "divergence, see "
                               "tests/kernels/test_aot_contract_b_class.py)"},
            "cpp": {"status": "production",
                    "note": "setup_hip.py wheel (merge_attn_states.cu port "
                            "from sglang-das); all-masked rows arrive NaN "
                            "from the kernel and are nan_to_num'd to the "
                            "pinned 0/-inf in the python wrapper"},
            "emu": {"status": "production",
                    "note": "torch fallback (CPU / no-triton); optional "
                            "v_merged/s_merged out params per upstream "
                            "python wrapper"},
        },
    },
    "concat_mla": {
        "var": None,
        "summary": "MLA concat copies: concat_mla_k (in-place "
                   "(T,128,192)), concat_mla_absorb_q (allocating "
                   "(...,576))",
        "backends": {
            "triton": {"status": "production",
                       "note": "row-copy kernel; bf16/3D/unit-stride/16B "
                               "contract checks mirror concat_mla.cu"},
            "cpp": {"status": "production",
                    "note": "setup_hip.py wheel: concat_mla_absorb_q_hcu.cu "
                            "(as-is from sglang-das) + concat_mla_k_hcu.cu "
                            "(plain uint4 rewrite — the CUDA original rides "
                            "NV PTX no-allocate intrinsics)"},
            "emu": {"status": "production",
                    "note": "strided torch copies / torch.cat fallback"},
        },
    },
    "copy_to_gpu_no_ce": {
        "var": None,
        "summary": "small pinned int32 H2D, N in {32,64,72} "
                   "(upstream copy.cu)",
        "backends": {
            "emu": {"status": "production",
                    "note": "output.copy_(input); the upstream no-CE trick "
                            "(values in kernel launch params) is "
                            "CUDA-runtime-only — numerically identical, "
                            "mechanism differs (no triton equivalent)"},
            "cpp": {"status": "production",
                    "note": "setup_hip.py wheel: the REAL no-CE path "
                            "(copy.cu InputArray — values ride the kernel "
                            "launch parameters, which the HIP runtime "
                            "supports too)"},
        },
    },
    "per_token_group_quant_8bit": {
        "var": None,
        "summary": "sgl_per_token_group_quant_8bit bridge, v1 + v2 "
                   "variants (C-class gap: the python seam was missing "
                   "entirely — callers hit AttributeError)",
        "backends": {
            "emu": {"status": "production",
                    "note": "torch ports of both upstream kernels; v1: "
                            "eps-floor amax, x/y_s division, int8 cast "
                            "TRUNCATES; v2: eps==1e-10 enforced, min/max "
                            "must match dst dtype, two scale directions "
                            "(stored dequant scale_inv; the quant "
                            "multiplier is its reciprocal), ue8m0 via "
                            "DeepEP fast_log2_ceil bits, fuse_silu_and_mul "
                            "in input dtype, DeepEP masked_m layout read "
                            "ON DEVICE (graph-capturable). "
                            "Contract anchors: "
                            "tests/kernels/test_aot_contract_quant.py"},
            "cpp": {"status": "production",
                    "note": "setup_hip.py wheel: plain 16-lane-per-group "
                            "ports of both variants (no flashinfer vec_t / "
                            "PDL / NV PTX); contracts bit-identical incl. "
                            "int8 truncation and packed ue8m0 column-major "
                            "scales; masked_m row limit read on device "
                            "(per-expert row guard) — graph-capturable"},
        },
    },
    "platform_detect": {
        "var": "HCU_PLATFORM_SEMANTICS",
        "summary": "sglang 平台判定语义（§0.5 is_cuda 路线的落地点）",
        "backends": {
            "cuda": {"status": "production",
                     "note": "default (§0.5)；sglang is_cuda/is_hip/platforms "
                             "统一回 CUDA 语义，新模型天然走 CUDA 分支"},
            "hip": {"status": "validated",
                    "note": "legacy 适配路线；降级调试 / A-B 对照"},
        },
    },
    "model_env": {
        "var": "HCU_MODEL_ENV",
        "summary": "模型感知 env 自动化（R-08 B 类）",
        "backends": {
            "auto": {"status": "production",
                     "note": "ModelRunner init 按 model_config setdefault："
                             "DSA 模型关两项融合（无 HIP 臂）、fp16 GDN 底模"
                             " conv dtype float16；显式 export 永远赢"},
            "off": {"status": "production",
                    "note": "退回手敲 env（triage）"},
        },
    },
    "sglang_cpu_worker": {
        "var": "HCU_SGLANG_CPU_WORKER_ISOLATION",
        "summary": "SGLang 纯 CPU 服务进程离卡（detokenizer worker / router、"
                   "scheduler 已预拉起的 DP controller、文本模型的 HTTP tokenizer "
                   "worker）",
        "backends": {
            "off": {"status": "production",
                    "note": "默认；不补丁。DTK 2610 发版镜像实测这些进程只打开 "
                            "/dev/kfd、不挂卡（无显存、无计算队列）"},
            "on": {"status": "validated",
                   "note": "spawn 时父进程发一次性环境提示，子进程 sitecustomize "
                           "在导入 torch 前把 HIP/CUDA 可见性都置 -1 且不装桥；"
                           "多模态模型的 HTTP worker 不隔离"},
        },
    },
    "kv_pool_strides": {
        "var": None,
        "summary": "KV 池 stride 张量构造（行为还原：torch2.11 不能从 "
                   "numpy 标量推 dtype）",
        "backends": {
            "text-patch": {"status": "production",
                           "note": "int(np.prod(...))，白名单 needle"},
        },
    },
    "dist_broadcast": {
        "var": None,
        "summary": "TP init 广播 payload（行为还原：torch2.11 dlpack 只读 "
                   "BufferError）",
        "backends": {
            "writable-copy": {"status": "production",
                              "note": "common.np.frombuffer 代理返回可写副本"},
        },
    },
    "fused_a_gemm": {
        "var": None,
        "summary": "DeepSeek-V3 fused QKV-A GEMM 最小延迟路径 "
                   "(deepseek_v2 prepare_qkv_latent / q_b_proj_forward、"
                   "nemotron_h latent MLP)",
        "backends": {
            "cuda-only-kernel-off": {
                "status": "candidate",
                "note": "HIP 恒不具备：kernel 仅 __CUDA_ARCH__>=900，且申请"
                        "约 192KB 动态 LDS（本机 64KB/block），capture 期 "
                        "set_max_dynamic_smem 报 invalid argument；资格判定 "
                        "rebind 为 False 后各层走自身 linear。注册/dispatch "
                        "契约已覆盖，模型级验收归全量模型双机服务",
            },
        },
    },
    "triton_pdl": {
        "var": None,
        "summary": "在缺少 griddepcontrol 的 HCU 上关闭 Triton PDL",
        "backends": {
            "strip": {"status": "production",
                      "note": "前端将 grid_dependency_* 降为空操作，make_amdgcn 后端剔除 griddepcontrol 指令"},
        },
    },
    "triton_libdevice": {
        "var": None,
        "summary": "triton extra.cuda libdevice -> hip/OCML 重定向（is_cuda "
                   "语义选路修正）",
        "backends": {
            "hip-redirect": {"status": "production",
                             "note": "__nv_* -> __ocml_*；hip 缺的名响亮 stub"},
        },
    },
    "diffusion_fp32_numerics": {
        "var": None,
        "summary": "SGLang diffusion FP32 算术原语，仅在可见设备均为 gfx936 时启用",
        "backends": {
            "triton": {
                "status": "candidate",
                "note": "gfx936 上实测乘法与精确除法逐位对拍，倒平方根最大误差 1 ULP。",
            },
        },
    },
    "diffusion_bf16_gemm": {
        "var": None,
        "summary": "SGLang Diffusion DTK BF16 线性投影",
        "backends": {
            "dtk": {
                "status": "candidate",
                "note": "gfx936 显式 opt-in，BF16 输入输出及 FP32 累加。快关恢复 Torch。",
            },
        },
    },
    "diffusion_fa2": {
        "summary": "SGLang Diffusion FA / FA2 后端",
        "backends": {
            "vendor": {
                "status": "candidate",
                "note": "FA 保留官方后端标识，packed varlen 走 DTK FA2；显式 FA2 的 dense 与 packed 均走 DTK。"
                        "vendor_fa 快关恢复 FA 上游选路并拒绝显式 FA2。",
            },
        },
    },
    "diffusion_sol_attn": {
        "var": None,
        "summary": "SGLang Diffusion Sol-Attn DAS 后端",
        "backends": {
            "triton": {
                "status": "candidate",
                "note": "gfx936 BF16、head dim 128。显式 sol_attn 选择 DAS Triton，dense 步和层使用 DTK FA2。",
            },
        },
    },
    "flash_attention": {
        "var": "HCU_FA_IMPL",
        "summary": "fa3 backend 注意力面（kvcache 分页/统一窗 + varlen prefill）",
        "backends": {
            "vendor": {"status": "candidate",
                       "note": "DTK flash_attn 2.8.4 wheel（gfx93x kernel）；"
                               "uniform-window 离线对拍逐位等，但真实 decode "
                               "词汤（2026-10-12 bw7，gfx936 wheel paged 内核"
                               "问题）；=vendor 显式 opt-in 做 A-B。"
                               "非分页 BF16/FP16 dense/packed FA2 桥保留 batch、"
                               "out、LSE 与已缓存 dispatcher 入口；"
                               "vendor_fa 快关回 triton，见 docs/dense-flashattention.md"},
            "emu": {"status": "production",
                    "note": "chunked online-softmax torch 模拟（默认；全契约 "
                            "graph-safe）"},
            "triton": {"status": "candidate",
                       "note": "分页 triton 核（自研，fp32 累加）：decode L=1 "
                               "+ 宽窗 L>1 bottom-right causal 全接（"
                               "tests/tools/_test_paged_attn_triton.py 10/10 "
                               "双卡型 ALL-PASS；decode 4.7×、prefill ~7× "
                               "emu）；页号 int64 展开；"
                               "varlen 预填充面=自研 fa_varlen_triton.py"
                               "（ragged dense K/V、fp32+ieee dot、swa + "
                               "fp8-KV descale、静态 grid 图安全；哨兵 "
                               "test_fa_varlen_triton.py 三段式 + "
                               "capture-replay + 零长序列 pit）；"
                               "Dv!=D/fp8-q/softcap/qv/sinks 面仍 emu"
                               "（已对拍，性能待另一设备复核）。"
                               "Serving A/B executed 2026-10-19 (glm53f "
                               "tp4 zero-env vs HCU_FA_IMPL=triton, "
                               "validation-host-26): quality+perf parity <=8k ctx "
                               "(anchors/decode 8.27 tok/s identical/"
                               "prefill within +-10%/LONGCTX facts pass); "
                               "first boot killed by a wrapper bug="
                               "q_v face (only_qv+qv) dropped by the ops "
                               "rebind -> emu assert (fixed 2759711). "
                               "RED AT THE EDGE (superseded): long-ctx "
                               "(11k tok, 8192+2797 chunks) killed the "
                               "triton-arm server 2/2 boots -- root cause "
                               "was the emu's un-tiled (maxL x C) score "
                               "slabs, FIXED for ALL arms by the q-row "
                               "sub-tile (c59135b, peak 22.02 -> 6.80 GiB "
                               "on the 8192-face; fp64 golden 0.0046; "
                               "one-pit test_extend_face_peak_bounded). "
                               "Post-fix serving verdict (2026-10-19, "
                               "torch arm on c59135b): wall 11k x3 green "
                               "(11.3s, = auto arm), full battery green, "
                               "anchors byte-identical to the auto arm "
                               "(the pre-fix textual drift was the same "
                               "tile sensitivity), LONGCTX-6k 28.4 -> "
                               "3.1s (~9x, tile working-set bonus), "
                               "decode 8.27 tok/s unchanged. Stays "
                               "catalog validated/candidate: glm53f's "
                               "q_v paged face keeps the emu, so flipping "
                               "the default is inert on this model -- "
                               "promote when a model exercising the "
                               "triton core passes serving A/B."},
        },
    },
    "sglang_tree_sampling": {
        "var": None,
        "summary": "SGLang target-only speculative tree sampling",
        "backends": {
            "triton": {"status": "candidate",
                       "note": "Tree traversal, residual mass and CDF sampling; FP32 contiguous upstream ABI; full stochastic serving pending"},
        },
    },
    "sampling": {
        "var": None,
        "summary": "top-k/top-p/min-p renorm+sample（§0.5 is_cuda sampler 面）",
        "backends": {
            "torch": {"status": "production",
                      "note": "masked filter->renorm->multinomial，fp32；"
                              "每 decode 一步一次，torch 档合理起步"},
            "triton": {"status": "planned",
                       "note": "与 flashinfer renorm 核对拍后可选"},
        },
    },
    "linear_attn_gdn": {
        "var": "HCU_LINEAR_ATTN_GDN",
        "summary": "GDN/gated-delta-rule 线性注意力（sglang fla 面）",
        "backends": {
            "triton": {"status": "production",
                       "note": "上游 fla triton 核（auto 末档 / aiter 失败"
                               "回退；gfx93x wave64 友好，BT=64）"},
            "aiter": {"status": "validated",
                      "note": "auto 首选（2026-11 档位：aiter > triton）："
                              "DTK aiter CK/triton 核路由（fwd_h 状态递推 "
                              "blockdim64 + packed decode 同契约直换绑，"
                              "K=V=128）：门禁 6/6（h 逐位一致、状态池写回 "
                              "≤1e-4 fp32 舍入）+ Qwen3.5-27B TP4 e2e 四锚点"
                              "全对（2026-10-13 bw7）；decode graph 36 桶捕"
                              "获 577s→20.9s；=aiter 显式启用，=triton "
                              "强制上游核"} ,
        },
    },
    "linear_attn_gdn_verify": {
        "var": "HCU_LINEAR_ATTN_GDN_VERIFY",
        "summary": "SGLang GDN MTP target verification",
        "backends": {
            "aiter_hip": {"status": "experimental",
                          "note": "Opt-in packed H8/HV24 or H16/HV48 BF16 draft4 on gfx936/gfx938"},
            "auto": {"status": "production",
                     "note": "default policy: qualified DTK2610 stack, BF16 packed "
                             "H8/HV24, FP32 state/snapshots, gfx936/gfx938, no fixed batch ceiling, draft4 -> AITER; "
                             "other environments/contracts retain upstream"},
            "triton": {"status": "production",
                       "note": "explicit upstream rollback; also auto fallback"},
            "aiter": {"status": "validated",
                      "note": "vendor verify bridge in gdn_aiter.py; BF16 K=V=128, FP32 "
                              "contiguous state/snapshots; gfx936 eager/Graph reference "
                              "and Qwen3.6 TP2 MATH500/serving passed 2026-11-14"},
        },
    },
    "fused_moe": {
        "var": "HCU_FUSED_MOE_IMPL",
        "summary": "w8a8 fused MoE experts (standard dispatch, "
                   "triton runner entry; deepep runner unaffected)",
        "backends": {
            "triton": {"status": "production",
                       "note": "stock kernel; default fallback"},
            "aiter": {"status": "validated",
                      "note": "DTK aiter_moe; blockwise->ASM tuned csv, "
                              "channelwise->moe_c; rel 0.02-0.04 gate "
                              "PASS (validation-host-18 gfx938); unlisted shapes "
                              "auto-fallback to triton; swiglu_limit overrides gemm1_clamp_limit at the vendor boundary"},
        },
    },
    "flashmla_kv_indices": {
        "var": None,
        "summary": "FlashMLA static-pool page-table import compatibility",
        "backends": {
            "triton": {
                "status": "candidate",
                "note": "Reuse SGLang's existing page64 kernel with optional starts "
                        "and explicit strides; no host tensor reads or new index math.",
            },
        },
    },
    "w4a8_contiguous_gemm": {
        "var": None,
        "summary": "DTK W4A8 HIPC code-object ABI compatibility",
        "backends": {
            "dtk": {
                "status": "candidate",
                "note": "Optional gfx936 COV5 extension for pinned DeepGEMM b061ec; "
                        "preserves INT8 activations, native wrapper and cached aliases. "
                        "Explicit WASP1006 requests are rejected; full P/D pending.",
            },
        },
    },
    "w4a16_moe": {
        "var": "HCU_W4A16_MOE_IMPL",
        "summary": "W4A16 fused MoE experts (moe_wna16 AWQ/GPTQ-int4 line)",
        "backends": {
            "triton": {"status": "production",
                       "note": "stock MoeWNA16 triton arm; auto answers it "
                               "until the deepgemm tier passes serving A/B"},
            "deepgemm": {"status": "candidate",
                         "note": "R-05 bridge 2026-10-19: DTK deepgemm "
                                 "masked w4a16 grouped C++ GEMMs as the "
                                 "experts compute behind a hand dispatch/"
                                 "silu/combine pipeline (eager-only v1 -- "
                                 "capture/inplace stay on triton). Engage "
                                 "guards: no-zeros symmetric (q-8)*s (same "
                                 "fixed convention as the wheel), group "
                                 "32/64/128 (one-time scale expansion to "
                                 "the g32 grid), K%128/I%128/2I%16 "
                                 "aligned, qweight already in the wheel's "
                                 "b layout so engagement is a marlin "
                                 "repack + cached scale expansion only. "
                                 "Recon rel 0.0022; three-tier gate "
                                 "tests/kernels/test_w4a16_moe_deepgemm.py; "
                                 "bench vs triton + e2e pending."},
        },
    },
    "ct_channel_w4a8_components": {
        "var": None,
        "summary": "Channel INT4 / token INT8 components and explicit BF16 "
                   "DeepEP LL route candidate; model acceptance pending",
        "backends": {
            "triton": {
                "status": "candidate",
                "note": "w4a8_int8_triton: masked absmax/127.5 ties-even INT8 "
                        "quantization and integer INT8 x signed INT4 GEMM with "
                        "FP32 token/channel scaling. CPU layer oracle is checked "
                        "against compressed-tensors 0.17.0. 13 numeric/changed-input "
                        "graph tests passed on validation-host-b GPU4, including capacity1024; "
                        "iteration72 records exact candidate bytes. No serving "
                        "integration or model accuracy acceptance. Explicit "
                        "w4a8_int8_native_triton retains FP32/BF16/FP16 scale "
                        "and quotient rounding and dtype-specific zero epsilon; "
                        "iteration83 has 58 CPU reference and 12 HCU component "
                        "tests, including exact integer GEMM rescaling. Neither "
                        "contract waives the FP32 expert-chain failures. "
                        "Explicit native-storage integer expert with a single "
                        "FP32 SiLU-times-up product store: iteration86 has "
                        "69 CPU reference and 18 HCU component/graph tests "
                        "passed. Explicit HCU_W4A8_MOE=int8 retains activation "
                        "metadata and reuses the official raw INT4 loader; "
                        "fresh selector/DeepEP LL ABI and synthetic graph "
                        "integration checked on validation-host-a. Restricted runner options, "
                        "distributed dispatch/combine and model acceptance pending.",
            },
        },
    },
    "int8_linear_gemm": {
        "var": None,
        "summary": "SGLang CT and explicit W8A8 INT8 linear scaled GEMM",
        "backends": {
            "triton": {
                "status": "candidate",
                "note": "Existing sgl_kernel.gemm_int8 ABI; both official consumer "
                        "globals bound without replacing methods or source writes. "
                        "Functional/numeric probes required; no performance promotion.",
            },
        },
    },
    "hadamard": {
        "var": "HCU_HADAMARD_IMPL",
        "summary": "SGLang DSA indexer rotate_activation Hadamard transform",
        "backends": {
            "triton": {
                "status": "candidate",
                "note": "Radix-2 butterfly (reshape/permute/split/join, no "
                        "warp-shuffle — the class DTK rejects from the CUDA "
                        "JIT); fp32 compute, 2^k contract, graph-capture "
                        "safe. Oracle parity cos=1.0 fp32 n<=4096; bf16 "
                        "bit-exact vs emu.",
            },
            "emu": {
                "status": "candidate",
                "note": "Torch Sylvester matrix multiply reference (A/B "
                        "probe; 64MB streamed per call at n=4096).",
            },
        },
    },
    "per_token_quant": {
        "var": "HCU_QUANT_IMPL",
        "summary": "per-token fp8/int8 quant (dynamic)",
        "backends": {
            "torch": {"status": "production",
                      "note": "upstream natives（scaled_fp8_quant torch "
                              "fallback+triton raw group；rowwise 包装在 "
                              "HIP NameError=断，quant_aiter 桥修复）"},
            "aiter": {"status": "candidate",
                      "note": "R-09③ 2026-10-19 落位（quant_aiter 桥，"
                              "auto 默认）：rowwise=行为还原（HIP NameError "
                              "修复）+group plain 臂 15.1×（尺度与金标准"
                              "逐位一致/q RTN 命中 99.8%）+scaled 两 "
                              "dynamic natives=上游 SGLANG_USE_AITER 同款"
                              "调用（static 恒原生：aiter 轮 kernel 无 "
                              "clamp，|x/s|>448 溢出 NaN 21% 实证）+整行 "
                              "fused "
                              "silu+quant 臂（R-09②，7.5×）；门禁 "
                              "tests/kernels/test_quant_aiter_gfx938.py；"
                              "异形臂恒走上游、aiter 失败 log-once 回退；"
                              "production 晋级待 fp8 模型 serving A/B"},
            "lightop": {"status": "planned",
                        "note": "per-token quant family wired through "
                                "HCU_QUANT_IMPL=lightop (explicit A/B; "
                                "group/rowwise/fused probe the wheel and "
                                "fall back per arm); auto stays aiter"},
        },
    },
}

for _op, _providers in _DEEPINFER_CATALOG.items():
    if _op in BACKEND_CATALOG:
        raise RuntimeError("Duplicate catalog operator: " + _op)
    BACKEND_CATALOG[_op] = {
        "var": None,
        "summary": _op,
        "backends": {name: {"status": item["status"], "note": item["limitations"],
                            "implementation": item["implementation"]}
                     for name, item in _providers.items()},
    }

CONFIG_NAME = "hcu_adapter"
_STATE = {"loaded": False, "path": None, "ops": {}, "overrides": {}, "hosts": {}}


def _candidate_paths():
    out = []
    from . import hcu_env

    env, _ = hcu_env.resolve("HCU_CONFIG")
    if env:
        out.append(env)
    # infra/ is an implementation detail; deployment files remain beside
    # sitecustomize.py, both in a checkout and in an installed wheel.
    for base in (os.getcwd(), Path(__file__).absolute().parents[2]):
        for ext in ("yaml", "yml", "json"):
            out.append(os.path.join(base, f"{CONFIG_NAME}.{ext}"))
    return out


def _parse_file(path):
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".json"):
            return json.load(f)
        import yaml  # sglang hard-dep; present wherever the adapter runs

        return yaml.safe_load(f)


def _validate(doc, path):
    if not isinstance(doc, dict):
        raise HcuConfigError(f"{path}: top level must be a mapping")
    ver = doc.get("version")
    if ver != 1:
        raise HcuConfigError(
            f"{path}: unsupported version {ver!r} (expected 1)"
        )
    if "runtime" in doc:
        raise HcuConfigError("Move DeepInfer runtime settings into hosts.deepinfer")
    hosts = doc.get("hosts", {})
    if not isinstance(hosts, dict) or set(hosts) - {"deepinfer", "sglang"}:
        raise HcuConfigError("Only hosts.deepinfer and hosts.sglang are supported")
    if "sglang" in hosts:
        from .glm53_launch import LAUNCH_KEYS

        options = hosts["sglang"]
        if not isinstance(options, dict) or set(options) != {"env"}:
            raise HcuConfigError("Expected hosts.sglang.env")
        env = options["env"]
        if not isinstance(env, dict) or set(env) - LAUNCH_KEYS:
            raise HcuConfigError("Unknown SGLang launch environment setting")
        if any(not isinstance(v, (str, int)) or isinstance(v, bool) for v in env.values()):
            raise HcuConfigError("hosts.sglang.env values must be strings or integers")
    if "deepinfer" in hosts:
        options = hosts["deepinfer"]
        allowed = {"artifacts", "physical_device_count", "allow_cuda_graph", "tilelang_backend", "grouped_gemm_backend"}
        if not isinstance(options, dict) or set(options) - allowed:
            raise HcuConfigError("Unknown DeepInfer host setting")
        for key, value in options.items():
            if key == "artifacts" and (not isinstance(value, str) or not value):
                raise HcuConfigError("hosts.deepinfer.artifacts must be a nonempty path")
            if key == "physical_device_count" and (type(value) is not int or value <= 0):
                raise HcuConfigError("hosts.deepinfer.physical_device_count must be a positive integer")
            if key == "allow_cuda_graph" and type(value) is not bool:
                raise HcuConfigError("hosts.deepinfer.allow_cuda_graph must be a boolean")
            if key.endswith("_backend") and value not in ("triton", "torch"):
                raise HcuConfigError("hosts.deepinfer backends must be triton or torch")
    ops = doc.get("ops", {})
    if not isinstance(ops, dict):
        raise HcuConfigError(f"{path}: 'ops' must be a mapping")
    overrides = {}
    chosen = {}
    for op, backend in ops.items():
        if op not in BACKEND_CATALOG:
            raise HcuConfigError(
                f"{path}: unknown op {op!r}; known ops: "
                + ", ".join(sorted(BACKEND_CATALOG))
            )
        spec = BACKEND_CATALOG[op]
        if not isinstance(backend, str):
            raise HcuConfigError(
                f"{path}: ops.{op}: backend must be a string, got "
                f"{backend!r}"
            )
        if backend not in spec["backends"]:
            raise HcuConfigError(
                f"{path}: ops.{op}: unknown backend {backend!r}; "
                f"available: "
                + ", ".join(sorted(spec["backends"]))
            )
        status = spec["backends"][backend]["status"]
        if status == "planned":
            raise HcuConfigError(
                f"{path}: ops.{op}: backend {backend!r} is catalogued "
                f"but not wired yet (planned); selectable backends: "
                + ", ".join(
                    sorted(
                        b for b, s in spec["backends"].items()
                        if s["status"] not in ("planned", "broken", "retired")
                    )
                )
            )
        if status == "retired":
            note = spec["backends"][backend].get("note", "")
            raise HcuConfigError(
                f"{path}: ops.{op}: backend {backend!r} is retired from "
                f"runtime routing (governance 3b-9) and refused: {note} "
                "Selectable backends: "
                + ", ".join(
                    sorted(
                        b for b, st in spec["backends"].items()
                        if st["status"] not in
                        ("planned", "broken", "retired")
                    )
                )
            )
        if status == "broken":
            note = spec["backends"][backend].get("note", "")
            raise HcuConfigError(
                f"{path}: ops.{op}: backend {backend!r} is known-broken "
                f"and refused: {note} Selectable backends: "
                + ", ".join(
                    sorted(
                        b for b, s in spec["backends"].items()
                        if s["status"] not in ("planned", "broken", "retired")
                    )
                )
            )
        chosen[op] = backend
        if spec.get("vars") is not None:  # compound op
            for var, val in spec["vars"][backend].items():
                overrides[var] = str(val)
        elif spec.get("var"):
            overrides[spec["var"]] = backend
    return chosen, overrides


def load(force=False):
    """Discover, parse and validate the config file (once).

    No file found -> quiet no-op (legacy env/auto/default behavior).
    Invalid file -> HcuConfigError (loud, at first use).
    """
    if _STATE["loaded"] and not force:
        return _STATE
    path = None
    for cand in _candidate_paths():
        if os.path.isfile(cand):
            path = cand
            break
    _STATE.update(loaded=False, path=path, ops={}, overrides={}, hosts={})
    if path is None:
        _STATE["loaded"] = True
        return _STATE
    doc = _parse_file(path)
    chosen, overrides = _validate(doc, path)
    _STATE.update(loaded=True, ops=chosen, overrides=overrides, hosts=doc.get("hosts", {}))
    return _STATE


def lookup(registry_var):
    """-> configured value for a registry variable, or None."""
    st = load()
    return st["overrides"].get(registry_var)


def path():
    return load()["path"]


def summary_line():
    """One startup line; empty string when no file is in effect."""
    st = load()
    if st["path"] is None:
        return ""
    ops = " ".join(f"{k}={v}" for k, v in sorted(st["ops"].items())) or "-"
    return f"HCU adapter config: {st['path']} ({ops})"
