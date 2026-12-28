# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 process defaults. This path runs before torch and SGLang imports."""

import argparse
import importlib.util
import json
import os
import sys
from functools import cache
from importlib import metadata
from pathlib import Path

_MARKER = "_HCU_GLM53_REEXEC_PID"
_FLASH = {"glm5_next", "glm5_next_text", "glm5next_text", "glm5v_next"}
_BASE = {
    "GLIBC_TUNABLES": "glibc.rtld.optional_static_tls=0x40000",
    "HSA_KERNARG_POOL_SIZE": "8388608",
    "ROC_AQL_QUEUE_SIZE": "131072",
    "HIP_KERNEL_BATCH_CEILING": "100",
    "OMP_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
_W4_PREFILL = {
    "HSA_FORCE_FINE_GRAIN_PCIE": "1",
    "HIP_D2H_DIRECT_COPY_THRESHOLD": "512",
    "HIP_D2H_HSAAPI_COPY_THRESHOLD": "512",
    "HIP_D2H_DISABLE_COPY_BUFFER": "0",
    "HIP_H2D_DIRECT_COPY_THRESHOLD": "32768",
    "HIP_H2D_HSAAPI_COPY_THRESHOLD": "32768",
    "HIP_H2D_DISABLE_COPY_BUFFER": "0",
}
_DEEPEP = {
    "ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX": "288",
    "ROCSHMEM_MAX_NUM_CONTEXTS": "96",
    "ROCSHMEM_IB_GID_INDEX": "0",
    "ROCSHMEM_IPC_MNVL": "0",
}
LAUNCH_KEYS = set(_BASE) | set(_W4_PREFILL) | set(_DEEPEP) | {
    "SGLANG_PLUGINS", "HCU_SLIMQUANT", "HIP_KERNEL_EVENT_SYSTENFENCE",
    "GPU_FORCE_BLIT_COPY_SIZE", "GPU_MAX_HW_QUEUES", "HIP_GRAPH_ACCUMULATE_DISPATCH",
    "HIP_GRAPH_USE_CMD_CACHE", "ROCSHMEM_HEAP_SIZE", "ROCSHMEM_ALLOWED_IBV_DEVICES",
    "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "NCCL_IB_HCA", "IB_DEVICES",
    "MC_TE_FILTERS", "MC_ALLOWED_IBV_DEVICES", "AITER_AR_TRANSPORT", "AITER_AR_MAX_SIZE_MB",
}


@cache
def _hcu_entry_point():
    group = "sglang.srt.plugins"
    try:
        entries = metadata.entry_points(group=group)
    except TypeError:  # Python 3.9
        entries = metadata.entry_points().get(group, ())
    return any(entry.name == "hcu" for entry in entries)


def _selects_hcu(plugins):
    # SGLang treats only an unset or empty whitelist as unrestricted.
    return not plugins or "hcu" in (item.strip() for item in plugins.split(","))


def hcu_plugin_active(env=os.environ):
    return (
        _selects_hcu(env.get("SGLANG_PLUGINS"))
        and _hcu_entry_point()
        and importlib.util.find_spec("hcu_sglang") is not None
    )


def model_kind(config):
    """Accept both JSON and the ModelRunner's HF config objects."""
    def get(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    text = get(config, "text_config") or config
    kind = get(text, "model_type") or get(config, "model_type")
    shape = get(text, "hidden_size"), get(text, "n_routed_experts")
    if isinstance(kind, str) and kind in _FLASH and shape == (4096, 288):
        return "glm53-flash"
    if kind == "glm_moe_dsa" and shape == (6144, 256) and get(text, "num_hidden_layers") == 78:
        return "glm53"
    return None


def _compressed(groups):
    if not isinstance(groups, dict) or not groups:
        return None
    formats = set()
    for group in groups.values():
        if not isinstance(group, dict):
            return None
        w = group.get("weights")
        a = group.get("input_activations")
        if not isinstance(w, dict) or not isinstance(a, dict):
            return None
        if (a.get("type"), a.get("num_bits")) != (w.get("type"), 8):
            return None
        if w.get("type") == "float" and w.get("num_bits") == 8:
            if (w.get("strategy") != "channel" or w.get("dynamic", False)
                    or a.get("strategy") != "token" or a.get("dynamic") is not True):
                return None
            formats.add("fp8")
        elif w.get("type") == "int" and w.get("num_bits") in (4, 8):
            formats.add("w4a8" if w["num_bits"] == 4 else "int8")
        else:
            return None
    if len(formats) == 1:
        return formats.pop()
    # Main-model experts can be INT4 alongside INT8 dense projections.
    return "w4a8" if formats == {"w4a8", "int8"} else None


def checkpoint_family(config, quantization=None):
    kind = model_kind(config)
    if not kind:
        return None
    text = config.get("text_config") or {}
    quant = (
        config.get("quantization_config") or text.get("quantization_config")
        or config.get("compression_config") or text.get("compression_config") or {}
    )
    if not isinstance(quant, dict):
        return None
    method = quant.get("quant_method")
    if quantization in ("slimquant_w4a8", "w8a8_int8"):
        method = quantization
    if isinstance(method, str) and method.startswith("slimquant_w4a8"):
        return kind + "-w4a8"
    if method in ("compressed-tensors", "compressed_tensors"):
        fmt = _compressed(quant.get("config_groups"))
    elif method in ("fp8", "w8a8_int8"):
        fmt = "fp8" if method == "fp8" else "int8"
    else:
        return None
    if fmt == "fp8" or (kind, fmt) in (("glm53", "w4a8"), ("glm53-flash", "int8")):
        return kind + "-" + fmt
    return None


def _server_args(argv, original):
    if not argv or not original or "--help" in argv or "-h" in argv:
        return None
    launcher = Path(argv[0]).name
    args = list(argv[1:])
    # sitecustomize sees "-m" and runpy later substitutes the module file.
    if len(original) > len(argv) and original[-len(argv) - 1] == "-m":
        launcher = original[-len(argv)]
    if launcher == "sglang" and args[:1] == ["serve"]:
        args = args[1:]
        if args[:1] == ["--model-type"]:
            args = args[2:]
        elif args and args[0].startswith("--model-type="):
            args = args[1:]
        if args and not args[0].startswith("-"):
            args = ["--model-path", *args]
    elif launcher not in (
        "sglang.launch_server", "hcu_sglang.launch_server", "hcu_sglang", "hcu-sglang-serve",
    ):
        return None

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--model-path", "--model", type=Path)
    parser.add_argument("--quantization", "--quant")
    parser.add_argument("--disaggregation-mode")
    parser.add_argument("--disaggregation-transfer-backend", default="mooncake")
    parser.add_argument("--disaggregation-ib-device")
    parser.add_argument("--moe-a2a-backend")
    parser.add_argument("--ep-size", "--expert-parallel-size", "--ep", type=int, default=1)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    try:
        return parser.parse_known_args(args)[0]
    except argparse.ArgumentError:
        return None  # Leave CLI diagnostics to SGLang.


def runtime_defaults(family, args, env):
    flash = family.startswith("glm53-flash-")
    prefill = args.disaggregation_mode == "prefill"
    decode = args.disaggregation_mode == "decode"
    fp8 = family.endswith("-fp8")
    w4 = family == "glm53-w4a8"
    defaults = _BASE.copy()
    if family.endswith("-w4a8") and hcu_plugin_active(env):
        defaults["HCU_SLIMQUANT"] = "0"
    defaults["GPU_MAX_HW_QUEUES"] = "4" if flash else ("5" if prefill else "3")
    if w4 and prefill:
        defaults.update(_W4_PREFILL)
    else:
        defaults.update(
            HIP_KERNEL_EVENT_SYSTENFENCE="1",
            GPU_FORCE_BLIT_COPY_SIZE="16",
            HIP_GRAPH_ACCUMULATE_DISPATCH="1" if fp8 or w4 else "0",
            HIP_GRAPH_USE_CMD_CACHE="1" if w4 else "0",
        )
    if env.get("NCCL_SOCKET_IFNAME"):
        defaults["GLOO_SOCKET_IFNAME"] = env["NCCL_SOCKET_IFNAME"]
    if args.moe_a2a_backend == "deepep" and args.ep_size > 1:
        defaults.update(_DEEPEP)
        heap = "1073741824"
        if fp8 and not decode:
            heap = "3173741824"
        elif flash and fp8:
            heap = "4737418240"
        defaults["ROCSHMEM_HEAP_SIZE"] = heap
        hca = env.get("NCCL_IB_HCA") or env.get("IB_DEVICES")
        if hca:
            defaults["ROCSHMEM_ALLOWED_IBV_DEVICES"] = hca
    if args.disaggregation_transfer_backend == "mooncake" and args.disaggregation_ib_device:
        defaults["MC_TE_FILTERS"] = defaults["MC_ALLOWED_IBV_DEVICES"] = args.disaggregation_ib_device
    if args.nnodes > 1 and not args.disable_custom_all_reduce and all(
        env.get(key, "1").lower() not in ("0", "false", "off", "no")
        for key in ("SGLANG_USE_AITER_AR", "HCU_AITER_AR")
    ):
        defaults.update(AITER_AR_TRANSPORT="fabric", AITER_AR_MAX_SIZE_MB="128")
    return defaults


def apply_launch_defaults(argv, original):
    pid = str(os.getpid())
    if os.environ.get(_MARKER) == pid:
        return
    args = _server_args(argv, original)
    if not args or not args.model_path:
        return
    # Probe without importing torch in the first interpreter.
    if not (Path("/dev/kfd").exists() or Path("/opt/hyhal").exists()):
        return
    try:
        config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    family = checkpoint_family(config, args.quantization)
    if not family:
        return

    from . import hcu_config

    settings = hcu_config.load()
    values = {**settings["overrides"], **settings["hosts"].get("sglang", {}).get("env", {})}
    configured = {key: str(v) for key, v in values.items() if key in LAUNCH_KEYS}
    inputs = {**values, **os.environ}
    if not _selects_hcu(inputs.get("SGLANG_PLUGINS")):
        return
    defaults = runtime_defaults(family, args, inputs)
    env = {**defaults, **configured, **os.environ}
    if env != os.environ:
        env[_MARKER] = pid
        os.execve(sys.executable, [sys.executable, *original[1:]], env)
