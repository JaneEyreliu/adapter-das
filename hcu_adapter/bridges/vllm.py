# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Official vLLM platform/runtime seams and shared custom-op glue."""

from __future__ import annotations

import logging
import os
from collections.abc import MutableMapping
from dataclasses import dataclass
from importlib import import_module, metadata
from pathlib import Path

from packaging.version import InvalidVersion, Version

from hcu_adapter.infra.extensions import (
    ExtensionContext,
    ExtensionReport,
    ExtensionStatus,
    ExtensionCommitError,
    RequiredExtensionError,
    activate_extensions,
)
from hcu_adapter.infra.runtime_lifecycle import ProcessLocalLifecycle

LOG = logging.getLogger("hcu.adapter")


SUPPORTED_VLLM_RELEASE_PREFIXES = frozenset({(0, 32), (0, 33)})
SUPPORTED_HCU_ARCHES = frozenset({"gfx928", "gfx92a", "gfx936", "gfx938"})
HYGON_PCI_VENDOR_ID = "0x1d94"
_PCI_DEVICES_ROOT = Path("/sys/bus/pci/devices")
_PLATFORM_CLASS = "hcu_adapter.bridges.vllm.HcuPlatform"
_FLASH_ATTN_CAPABILITY = "hcu-flash-attention"
_TOOLCHAIN_ROOTS = ("DTKROOT", "ROCM_PATH", "HIP_PATH")
_VLLM_RUNTIME_LIBRARY = "VLLM_CUDART_SO_PATH"
_REQUIRED_EXTENSIONS = "HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS"
_REQUIRED_CAPABILITIES = "HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES"
_FP4_INDEXER_CAPABILITIES = frozenset({
    "hcu-v41-fp8-indexer-eager-reference",
    "hcu-e2m1-packer-lowering",
})


class VllmCompatibilityError(RuntimeError):
    """Raised before an unsupported vLLM release can select HCU."""


class LatchedVllmRuntimeError(RuntimeError):
    """Raised when a required process-local action already failed."""


@dataclass(frozen=True)
class HcuDetection:
    detected: bool
    architecture: str | None
    reason: str


def is_supported_vllm_version(raw_version: str | None) -> bool:
    """Accept supported release lines; runtime ABI admission remains separate."""
    if raw_version is None:
        return False
    try:
        parsed = Version(raw_version)
    except (InvalidVersion, TypeError):
        return False
    return (
        parsed.epoch == 0
        and parsed.release[:2] in SUPPORTED_VLLM_RELEASE_PREFIXES
    )


def _installed_vllm_version() -> str | None:
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return None


def _installed_adapter_version() -> str:
    try:
        return metadata.version("sgl-kernel")
    except metadata.PackageNotFoundError as exc:
        raise VllmCompatibilityError(
            "adapter distribution metadata is unavailable: 'sgl-kernel'"
        ) from exc


def _ensure_vllm_compatible() -> str:
    version = _installed_vllm_version()
    if not is_supported_vllm_version(version):
        expected = ", ".join(
            ".".join(map(str, prefix)) + ".x"
            for prefix in sorted(SUPPORTED_VLLM_RELEASE_PREFIXES)
        )
        raise VllmCompatibilityError(
            f"unsupported vLLM release {version!r}; expected release line "
            f"{expected}; required runtime APIs must also be available"
        )
    return version


def _has_hygon_pci_device(
    pci_devices_root: Path = _PCI_DEVICES_ROOT,
) -> bool:
    """Check vendor identity without initializing an accelerator runtime."""
    try:
        vendor_files = pci_devices_root.glob("*/vendor")
        for vendor_file in vendor_files:
            try:
                vendor_id = vendor_file.read_text(encoding="ascii").strip().casefold()
            except OSError:
                continue
            if vendor_id == HYGON_PCI_VENDOR_ID:
                return True
    except OSError:
        return False
    return False


def detect_hcu(torch_module: object | None = None) -> HcuDetection:
    """Detect a supported HCU identity lazily; provider admission is separate."""
    if torch_module is None:
        if not _has_hygon_pci_device():
            return HcuDetection(
                False,
                None,
                "no Hygon PCI device evidence was found in sysfs",
            )
        try:
            import torch as torch_module
        except Exception as exc:
            return HcuDetection(
                False,
                None,
                f"unable to import Torch: {type(exc).__name__}: {exc}",
            )

    try:
        hip_version = torch_module.version.hip  # type: ignore[union-attr]
    except Exception as exc:
        return HcuDetection(
            False,
            None,
            f"unable to inspect Torch HIP support: {type(exc).__name__}: {exc}",
        )
    if hip_version is None:
        return HcuDetection(False, None, "Torch was not built with HIP support")

    try:
        accelerator = torch_module.cuda  # type: ignore[union-attr]
        if not accelerator.is_available():
            return HcuDetection(False, None, "no HIP accelerator is available")
        properties = accelerator.get_device_properties(0)
        architecture = str(properties.gcnArchName).strip().split(":", 1)[0]
    except Exception as exc:
        return HcuDetection(
            False,
            None,
            f"unable to read HCU device property: {type(exc).__name__}: {exc}",
        )

    if architecture not in SUPPORTED_HCU_ARCHES:
        return HcuDetection(
            False,
            architecture,
            f"unsupported HCU architecture: {architecture}",
        )
    return HcuDetection(True, architecture, "")


def configure_vllm_hip_runtime_path(
    environment: MutableMapping[str, str] | None = None,
) -> str | None:
    """Point vLLM's runtime wrapper at an existing DTK HIP library."""
    target = os.environ if environment is None else environment
    explicit = target.get(_VLLM_RUNTIME_LIBRARY)
    if explicit:
        return explicit

    visited = set()
    for variable in _TOOLCHAIN_ROOTS:
        raw_root = target.get(variable)
        if not raw_root:
            continue
        root = Path(raw_root)
        if not root.is_absolute():
            continue
        try:
            canonical_root = root.resolve(strict=True)
        except OSError:
            continue
        if canonical_root in visited:
            continue
        visited.add(canonical_root)
        try:
            resolved = (canonical_root / "lib" / "libamdhip64.so").resolve(
                strict=True
            )
            resolved.relative_to(canonical_root)
        except (OSError, ValueError):
            continue
        if not resolved.is_file():
            continue
        value = str(resolved)
        target[_VLLM_RUNTIME_LIBRARY] = value
        return value
    return None


def _require_vllm_hip_runtime_abi() -> None:
    """Admit the runtime through vLLM's own loader, without executing HIP ops.

    Its constructor resolves the actual loaded library before the configured
    fallback and binds the required symbols/types. Preserve that precedence
    and the operator's path spelling; do not duplicate its native ABI table.
    """
    try:
        wrapper = import_module(
            "vllm.distributed.device_communicators.cuda_wrapper"
        )
        wrapper.CudaRTLibrary()
    except Exception as exc:
        raise VllmCompatibilityError(
            "vLLM HIP runtime ABI admission failed before operator registration: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


class ProcessLocalActions(ProcessLocalLifecycle):
    """Supply only vLLM action identity and its existing public error type."""

    def __init__(self) -> None:
        super().__init__(runtime_action="vllm-runtime", error_type=LatchedVllmRuntimeError)

_RUNTIME_ACTIONS = ProcessLocalActions()


def extension_reports() -> tuple[ExtensionReport, ...]:
    """Return the latest process-local optimization activation reports."""
    return _RUNTIME_ACTIONS.extension_reports()


def _require_flash_capability() -> None:
    # Reports are process-local and cleared after fork. Do not activate or
    # repair extensions from a backend selector, or trust a parent report.
    require_extension_healthy(_FLASH_ATTN_CAPABILITY)


def require_runtime_healthy() -> None:
    """Refuse failed boot without activation, repair or backend selection.

    Unknown/healthy state is allowed; this is not evidence activation completed.
    Reports remain available after failure for diagnosis.

    Owner aggregation is deferred while the protected runtime callback is still
    running: owners are installed *by* that callback, so an owner that is
    requested but not yet installed is a boot-order fact, not a failure. The
    post-activation gate after ``run_once`` performs the full aggregation and
    remains the check that refuses "requested but never activated".
    """
    _RUNTIME_ACTIONS.require_runtime_healthy()
    if _RUNTIME_ACTIONS.runtime_action_in_progress():
        return
    from hcu_adapter.bridges.vllm_cutedsl_router import require_healthy as require_cutedsl_router_healthy

    require_cutedsl_router_healthy()
    from hcu_adapter.bridges.vllm_mhc import require_healthy as require_mhc_healthy
    from hcu_adapter.bridges.vllm_sparse_indexer import require_healthy as require_indexer_healthy

    require_mhc_healthy()
    require_indexer_healthy()
    from hcu_adapter.bridges.vllm_flashmla import require_healthy as require_flashmla_healthy

    require_flashmla_healthy()
    from hcu_adapter.bridges.vllm_flashmla_decode import require_healthy as require_flashmla_decode_healthy

    require_flashmla_decode_healthy()
    from hcu_adapter.bridges.vllm_sparse_flashmla import require_healthy as require_sparse_flashmla_healthy

    require_sparse_flashmla_healthy()
    from hcu_adapter.features.hy4.pcp_profile import require_healthy as require_hy4_profile_healthy
    require_hy4_profile_healthy()
    from hcu_adapter.bridges.vllm_pcp import require_healthy as require_pcp_healthy

    require_pcp_healthy()


def require_extension_healthy(capability: str) -> None:
    """Check a unique current-process ACTIVE owner without activation/repair."""
    _RUNTIME_ACTIONS.require_extension_healthy(capability)


def _configure_indexer_kv_dtype(vllm_config) -> None:
    """Resolve the paired V4.1 FP4 default before Core builds model/cache state."""
    from hcu_adapter.features.dsv41.fp4_indexer import (
        Fp4AdmissionError,
        default_requested,
        validate_config,
    )

    if not default_requested(vllm_config):
        return
    active = frozenset(
        capability
        for report in extension_reports()
        if report.status is ExtensionStatus.ACTIVE
        for capability in report.capabilities
    )
    if not _FP4_INDEXER_CAPABILITIES.issubset(active):
        return
    for capability in sorted(_FP4_INDEXER_CAPABILITIES):
        require_extension_healthy(capability)
    cache = vllm_config.cache_config
    provisional = (vllm_config.parallel_config.prefill_context_parallel_size == 1
                   and getattr(cache, 'user_specified_block_size', None) is False
                   and cache.block_size == getattr(cache, 'DEFAULT_BLOCK_SIZE', None))
    try:
        plan = validate_config(vllm_config, block_size=64 if provisional else None)
    except Fp4AdmissionError as exc:
        LOG.debug("Keeping DeepSeek V4.1 indexer_kv_dtype=auto: %s", exc)
        return
    if plan is None:
        return
    from hcu_adapter.features.dsv41.v41_fp8_indexer import fp4_reader_ready

    if fp4_reader_ready() is False:
        LOG.info("Keeping DeepSeek V4.1 indexer_kv_dtype=auto: FP4 reader unavailable")
        return
    if provisional:
        cache.block_size = plan.manager_block
    vllm_config.attention_config.indexer_kv_dtype = "mxfp4"
    LOG.info(
        "HCU DeepSeek V4.1 indexer_kv_dtype auto -> mxfp4 "
        "(paired FP4 providers active, explicit indexer_kv_dtype=fp8 selects FP8)"
    )


def install() -> None:
    """Defer vLLM activation to its official plugin discovery lifecycle."""


def _rocr_physical_ids(mask: str) -> list[int]:
    """Resolve ROCr selection tokens into AMD SMI handle indices."""
    devices = [item.strip() for item in mask.split(",")]
    if all(item.isdecimal() for item in devices):
        indices = [int(item) for item in devices]
    else:
        import amdsmi
        from vllm.platforms.rocm import with_amdsmi_context

        @with_amdsmi_context
        def resolve():
            handles = amdsmi.amdsmi_get_processor_handles()
            by_uuid = {}
            enumerate_gpu = getattr(amdsmi, "amdsmi_get_gpu_enumeration_info", None)
            for index, handle in enumerate(handles):
                uuid = None
                if enumerate_gpu is not None:
                    try:
                        uuid = enumerate_gpu(handle).get("hip_uuid")
                    except amdsmi.AmdSmiException:
                        pass
                if not uuid or not uuid.lower().startswith("gpu-"):
                    try:
                        serial = amdsmi.amdsmi_get_gpu_asic_info(handle).get("asic_serial")
                        unique_id = int(serial, 16)
                    except (amdsmi.AmdSmiException, TypeError, ValueError):
                        continue
                    if unique_id == 0:
                        continue
                    uuid = f"GPU-{unique_id:016x}"
                by_uuid.setdefault(uuid.lower(), []).append(index)

            indices = []
            for item in devices:
                if item.isdecimal():
                    indices.append(int(item))
                    continue
                token = item.lower()
                matches = []
                if token.startswith("gpu-") and 5 <= len(token) <= 20:
                    for uuid, uuid_indices in by_uuid.items():
                        if uuid.startswith(token):
                            matches.extend(uuid_indices)
                if len(matches) != 1:
                    raise ValueError(f"ROCR device UUID is missing or ambiguous: {item}")
                indices.append(matches[0])
            return indices

        indices = resolve()
    if len(set(indices)) != len(indices):
        raise ValueError("ROCR_VISIBLE_DEVICES resolves to duplicate GPU indices")
    return indices


def _dense_triton_mla_fallback():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    backend = AttentionBackendEnum.TRITON_MLA
    if not backend.is_overridden():
        # Core casts the prefix before projection even without DTK kernels.
        from hcu_adapter.bridges.vllm_mla_prefill_dtype import (
            install_w8a8_prefill_proj_dtype,
        )

        install_w8a8_prefill_proj_dtype()
    return backend


def _hcu_platform_class() -> type:
    """Build the official ROCm-derived platform only when vLLM requests it."""
    existing = globals().get("HcuPlatform")
    if existing is not None:
        return existing

    from vllm.platforms.rocm import RocmPlatform

    class _HcuPlatform(RocmPlatform):
        """Reuse official ROCm behavior under an HCU platform identity."""

        device_name = "hcu"

        @classmethod
        def get_device_uuid(cls, device_id: int = 0) -> str:
            # Native IPC supplies the current visible device ordinal. SMI
            # enumerates the unmasked physical GPUs, unlike HIP/HSA.
            mapper = getattr(cls, "visible_device_id_to_physical_device_id",
                             cls.device_id_to_physical_device_id)
            physical = mapper(device_id)
            rocr = os.environ.get("ROCR_VISIBLE_DEVICES", "")
            if rocr:
                devices = _rocr_physical_ids(rocr)
                if not 0 <= physical < len(devices):
                    raise ValueError("visible device is outside the ROCR device mapping")
                physical = devices[physical]
            return super().get_device_uuid(physical)

        @classmethod
        def get_unquantized_aiter_moe_compatibility(cls):
            # Optional v0.33 public seam; no global AITER/CDNA override.
            from hcu_adapter.bridges.vllm_moe_aiter import get_compatibility

            return get_compatibility()

        @classmethod
        def use_custom_allreduce(cls) -> bool:
            """Extend official admission only for healthy requested HCU AITER.

            The worker consumes this before constructing its communicator.
            Batch-invariant mode excludes AITER there; admitting it here would
            instead allocate the unrelated native C++ custom-AR provider.
            """
            require_runtime_healthy()
            from .vllm_allreduce import state

            status = state()  # Read-only; fatal state/policy drift must refuse.
            if super().use_custom_allreduce():
                return True
            from hcu_adapter.infra import hcu_env
            from vllm import envs

            if (
                hcu_env.resolve("HCU_AITER_AR", host="vllm")[1] not in ("explicit", "config")
                or not status.installed
                or status.available is not True
                or not status.selected
                or envs.VLLM_BATCH_INVARIANT
            ):
                return False
            detection = detect_hcu()
            return (
                detection.detected
                and detection.architecture in SUPPORTED_HCU_ARCHES
            )

        _worker_selector = None

        @classmethod
        def get_device_communicator_cls(cls):
            from vllm.config import get_current_vllm_config_or_none
            from .vllm_all2all import get_communicator_cls

            config = get_current_vllm_config_or_none()
            if config is not None:
                selected = get_communicator_cls(config.parallel_config.all2all_backend)
                if selected is not None:
                    return selected
            return super().get_device_communicator_cls()

        @classmethod
        def pre_register_and_update(cls, parser=None) -> None:
            super().pre_register_and_update(parser)
            from .vllm_cli import add_config_switches

            add_config_switches(parser)

        @classmethod
        def register_worker_selector(cls, selector):
            """Let one extension specialize the default worker after Core config."""
            if not callable(selector):
                raise TypeError("HCU worker selector must be callable")
            if cls._worker_selector is not None and cls._worker_selector is not selector:
                raise RuntimeError("HCU worker selector already has an owner")
            cls._worker_selector = staticmethod(selector)

        @classmethod
        def check_and_update_config(cls, vllm_config) -> None:
            require_runtime_healthy()
            from .vllm_cli import validate_config_switches
            from hcu_adapter.bridges.vllm_sparse_flashmla import configure_cache_dtype

            validate_config_switches(vllm_config)
            configure_cache_dtype(vllm_config)
            version = _installed_vllm_version()
            if version is not None and Version(version).release[:2] == (0, 33):
                from hcu_adapter.features.dsa.glm_flashmla import configure as configure_glm_flashmla

                configure_glm_flashmla(vllm_config, detect_hcu().architecture)
            _configure_indexer_kv_dtype(vllm_config)
            # Core validates the effective config and chooses its default worker.
            from hcu_adapter.bridges.vllm_moe_aiter import configure_padding_policy

            configure_padding_policy(vllm_config.kernel_config.moe_backend)
            worker_was_auto = vllm_config.parallel_config.worker_cls == "auto"
            super().check_and_update_config(vllm_config)
            from hcu_adapter.bridges.vllm_model_load import (
                OFFICIAL_MODEL_LOAD_WORKER,
                POST_MODEL_LOAD_WORKER,
            )

            parallel = vllm_config.parallel_config
            if (
                parallel.worker_cls == OFFICIAL_MODEL_LOAD_WORKER
                and parallel.distributed_executor_backend in ("uni", "mp")
            ):
                parallel.worker_cls = POST_MODEL_LOAD_WORKER
            if (worker_was_auto and cls._worker_selector is not None
                    and parallel.worker_cls in ("auto", OFFICIAL_MODEL_LOAD_WORKER,
                                                POST_MODEL_LOAD_WORKER)):
                parallel.worker_cls = cls._worker_selector(parallel.worker_cls, vllm_config)

        @classmethod
        def support_deep_gemm(cls) -> bool:
            # Only advertise the installed HCU grouped provider, not any
            # importable deep_gemm package on the host.
            from .vllm_deep_gemm import support_deep_gemm as _sdg

            return _sdg()

        @classmethod
        def get_kv_cache_config_builder_cls(cls, vllm_config) -> str:
            require_runtime_healthy()
            from .vllm_kv_cache import select_kv_cache_builder

            return select_kv_cache_builder(
                vllm_config, super().get_kv_cache_config_builder_cls(vllm_config)
            )

        @classmethod
        def get_attn_backend_cls(
            cls,
            selected_backend,
            attn_selector_config,
            num_heads=None,
        ) -> str:
            require_runtime_healthy()
            from hcu_adapter.infra import hcu_env
            from vllm.v1.attention.backends.registry import (
                AttentionBackendEnum,
            )

            # Keep the validated ordinary-attention default, but let the
            # official ROCm priority table choose specialized MLA backends.
            # Forcing TRITON_ATTN here makes both MLA and sparse MLA fail
            # capability validation before model weights are loaded.
            uses_mla = bool(getattr(attn_selector_config, "use_mla", False))
            uses_sparse = bool(
                getattr(attn_selector_config, "use_sparse", False)
            )
            if selected_backend is None and not (uses_mla or uses_sparse):
                selected_backend = AttentionBackendEnum.TRITON_ATTN
            if (uses_mla and not uses_sparse and selected_backend is None
                    and not hcu_env.vllm_custom_ops_allowed()
                    and attn_selector_config.kv_cache_dtype in (
                        "auto", "float16", "bfloat16", "fp8", "fp8_e4m3")):
                selected_backend = _dense_triton_mla_fallback()
            if selected_backend == AttentionBackendEnum.FLASH_ATTN:
                _require_flash_capability()
                # The owner publishes via vLLM's public backend registry.
                # Official ROCm selection owns class lookup and validation.
            if (
                selected_backend == AttentionBackendEnum.FLASHMLA
                and uses_mla
                and not uses_sparse
                and (
                    detect_hcu().architecture, attn_selector_config.kv_cache_dtype,
                ) in {
                    ("gfx936", "auto"),
                    ("gfx936", "bfloat16"),
                    ("gfx936", "fp8_e5m2"),
                    ("gfx938", "fp8_e4m3"),
                }
            ):
                if (not hcu_env.vllm_custom_ops_allowed()
                        and attn_selector_config.kv_cache_dtype != "fp8_e5m2"):
                    if not selected_backend.is_overridden():
                        selected_backend = _dense_triton_mla_fallback()
                else:
                    from hcu_adapter.kernels.vllm_dense_flashmla_dtk import register_backend

                    register_backend(attn_selector_config.kv_cache_dtype)
            if selected_backend == AttentionBackendEnum.FLASHMLA_SPARSE:
                from hcu_adapter.bridges.vllm_sparse_flashmla import require_available

                require_available()
            return super().get_attn_backend_cls(
                selected_backend,
                attn_selector_config,
                num_heads,
            )

    _HcuPlatform.__name__ = "HcuPlatform"
    _HcuPlatform.__qualname__ = "HcuPlatform"
    globals()["HcuPlatform"] = _HcuPlatform
    return _HcuPlatform


def __getattr__(name: str):
    """Expose HcuPlatform lazily without importing vLLM at adapter startup."""
    if name == "HcuPlatform":
        return _hcu_platform_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def hcu_platform_plugin() -> str | None:
    """Return the lazy HCU platform class only on a validated HCU host."""
    if not detect_hcu().detected:
        return None
    _RUNTIME_ACTIONS.run_once("vllm-platform", _ensure_vllm_compatible)
    return _PLATFORM_CLASS


def _ensure_hcu_platform_selected() -> None:
    platforms = import_module("vllm.platforms")
    selected = getattr(platforms, "current_platform")
    expected_class = _hcu_platform_class()
    selected_class = selected if isinstance(selected, type) else type(selected)
    if selected_class is not expected_class:
        selected_name = f"{selected_class.__module__}.{selected_class.__qualname__}"
        raise RuntimeError(
            f"vLLM selected platform {selected_name!r}; expected {_PLATFORM_CLASS!r}"
        )


def _log_post_install_bindings() -> None:
    """Diagnosability only: report bindings AFTER every install_* has run.

    The bootstrap-time "HCU adapter runtime:" summary and HCU_ADAPTER_DUMP
    snapshot are taken in common.install(), i.e. before any install_* in this
    function. They cannot say whether a bridge bound anything; this line and
    the rewritten dump can. It records state, it does not activate or repair.
    """
    from hcu_adapter.infra import hcu_env
    from hcu_adapter.infra import registry

    bound = registry.records()
    for op in ("vllm_flashmla_prefill", "vllm_flashmla_decode"):
        LOG.info("HCU adapter install-done: %s <- %s", op,
                 bound[op]["impl"] if op in bound else "NOT-BOUND")
    dump_path, _ = hcu_env.resolve("HCU_ADAPTER_DUMP")
    if dump_path and dump_path != "1":
        try:
            registry.dump(dump_path)
        except OSError as error:  # diagnostics must never break the boot
            LOG.warning("HCU adapter install-done: dump refresh failed: %s", error)


def hcu_runtime_plugin() -> None:
    """Apply the required vLLM runtime guards once in each HCU process."""
    # A healthy fork must first activate/adopt its inherited mHC registration;
    # the full read-only owner check runs after this process's runtime action.
    # Per-owner health may require activation. The canonical host guard must
    # still run before any owner starts, including in a forked child.
    _RUNTIME_ACTIONS.require_runtime_healthy()
    if not detect_hcu().detected:
        return None

    def initialize() -> None:
        # Parse before any operator registration. These are startup requirements,
        # inherited by spawned/forked workers, not runtime enable/disable knobs.
        required_extensions = _required_names(_REQUIRED_EXTENSIONS)
        required_capabilities = _required_names(_REQUIRED_CAPABILITIES)
        from hcu_adapter.infra import hcu_env

        if not hcu_env.vllm_custom_ops_allowed():
            LOG.info("VLLM_HCU_USE_CUSTOM_OPS=0: retaining upstream paths for optional vLLM operators")
        vllm_version = _ensure_vllm_compatible()
        _ensure_hcu_platform_selected()
        configure_vllm_hip_runtime_path()
        _require_vllm_hip_runtime_abi()
        if vllm_version.split(".")[:2] == ["0", "33"]:
            from hcu_adapter.bridges.vllm_audio import install as install_audio_wav_fallback

            install_audio_wav_fallback()
        from hcu_adapter.bridges.vllm_tokenizer_aliases import install as install_tokenizer_aliases

        install_tokenizer_aliases()
        from hcu_adapter.bridges import vllm_deep_gemm

        # Register the DTK deep_gemm alias before any FP8/MoE path resolves it;
        # vllm gates DeepGEMM on has_deep_gemm() plus the HCU platform override.
        vllm_deep_gemm.install()
        from hcu_adapter.bridges import vllm_deep_ep

        # DeepEP: translate vllm's upstream deep_ep dispatch signature to the
        # DTK fork (host-agnostic Buffer patch), for the MoE EP path.
        vllm_deep_ep.install()
        from hcu_adapter.bridges.vllm_fp8 import install as install_fp8_fallback

        install_fp8_fallback()
        from hcu_adapter.bridges.vllm_scaled_mm import install as install_scaled_mm

        install_scaled_mm()
        if Version(vllm_version).release[:2] == (0, 33):
            from hcu_adapter.bridges.vllm_cutedsl_router import install as install_cutedsl_router

            install_cutedsl_router()
            from hcu_adapter.bridges.vllm_input_quant_lightop import (
                install as install_input_quant_lightop,
            )
            from hcu_adapter.bridges.vllm_input_quant_int8_lightop import (
                install as install_input_quant_int8_lightop,
            )

            install_input_quant_lightop()
            install_input_quant_int8_lightop()
        from hcu_adapter.bridges.vllm_allreduce import prepare_runtime

        prepare_runtime()
        from hcu_adapter.bridges.vllm_mhc import install as install_mhc_fallback

        install_mhc_fallback()
        from hcu_adapter.bridges.vllm_sparse_indexer import install as install_sparse_indexer

        install_sparse_indexer()
        from hcu_adapter.bridges.vllm_sparse_flashmla import install as install_sparse_flashmla

        if install_sparse_flashmla():
            from hcu_adapter.features.dsa.glm_flashmla import SUPPORTED_ARCHES, register_model

            if detect_hcu().architecture in SUPPORTED_ARCHES:
                register_model()
        from hcu_adapter.bridges.vllm_flashmla import install as install_flashmla_prefill

        install_flashmla_prefill()
        from hcu_adapter.bridges.vllm_flashmla_decode import install as install_flashmla_decode

        install_flashmla_decode()
        from hcu_adapter.bridges.vllm_pcp import install as install_pcp

        install_pcp()
        from hcu_adapter.bridges.vllm_minimax_abi import install as install_minimax_abi

        install_minimax_abi()
        from hcu_adapter.bridges.vllm_minimax_sparse import install as install_minimax_sparse

        install_minimax_sparse()
        context = ExtensionContext(
            adapter_version=_installed_adapter_version(),
            vllm_version=vllm_version,
            requested_extensions=required_extensions,
            requested_capabilities=required_capabilities,
        )
        try:
            reports = activate_extensions(
                context, health_check_sink=_RUNTIME_ACTIONS.record_extension_health,
            )
        except (RequiredExtensionError, ExtensionCommitError) as exc:
            _RUNTIME_ACTIONS.record_extension_reports(exc.reports)
            raise
        _RUNTIME_ACTIONS.record_extension_reports(reports)
        _log_post_install_bindings()

    _RUNTIME_ACTIONS.run_once("vllm-runtime", initialize)
    require_runtime_healthy()


def _required_names(variable: str) -> frozenset[str]:
    """Read a comma-separated list; reject malformed nonempty requirements."""
    from hcu_adapter.infra import hcu_env

    raw, _source = hcu_env.resolve(variable)
    if not raw.strip():
        return frozenset()
    names = tuple(name.strip() for name in raw.split(","))
    if any(not name or any(char.isspace() for char in name) for name in names):
        raise ValueError(f"{variable} requires comma-separated non-empty names")
    return frozenset(names)


def install_rms_norm_bridge() -> bool:
    """Install the compatibility bindings consumed by the SGLang bridge.

    The SGLang startup chain calls this helper; the vLLM runtime plugin does not.
    Its six-argument fused shim has separate output destinations, unlike vLLM
    0.32's four-argument, in-place fused ABI. Do not install it in the vLLM
    runtime to replace the official RMS operators.
    """
    try:
        import vllm._custom_ops as custom_ops

        from sgl_kernel import rmsnorm
    except Exception:
        return False

    def rms_norm(out, input, weight, epsilon):
        rmsnorm(input, weight, epsilon, out=out)

    def fused_add_rms_norm(out, input, residual_out, residual, weight, epsilon):
        residual_destination = (
            residual if residual_out is residual else residual_out
        )
        residual_destination.copy_(residual)
        residual_destination.add_(input)
        rmsnorm(residual_destination, weight, epsilon, out=out)

    custom_ops.rms_norm = rms_norm
    custom_ops.fused_add_rms_norm = fused_add_rms_norm
    return True
