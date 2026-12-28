"""Preserve upstream tokenizer routing for the audited Hygon checkpoint mirror."""

from contextvars import ContextVar
from functools import wraps
from importlib import import_module, metadata
from pathlib import Path
import fnmatch
import posixpath
import re

from packaging.version import Version

from hcu_adapter.infra import registry
from hcu_adapter.infra.kill_switch import op_disabled

_OP = "vllm_tokenizer_aliases"
_UPSTREAM_PATTERN = "deepseek-ai/deepseek-r1-distill-llama-*"
_ALIASES = (
    "deepseek-r1-distill-llama-70b-quantized.w8a8",
    "hygon/deepseek-r1-distill-llama-70b-quantized.w8a8",
    "*/deepseek-r1-distill-llama-70b-quantized.w8a8",
)


_tokenizer_checkpoint = ContextVar("hcu_tokenizer_checkpoint", default=None)
_config_loader = None


class _CheckpointMatcher:
    def fnmatch(self, name, pattern):
        if pattern in _ALIASES and isinstance(name, str):
            checkpoint = _tokenizer_checkpoint.get()
            name, local = checkpoint if checkpoint is not None else (name, False)
            name = posixpath.normpath(name.lower())
            parts = name.split("/")
            for position, part in enumerate(parts[:-2]):
                if part.startswith("models--") and parts[position + 1] == "snapshots":
                    if (
                        part == "models--hygon--" + _ALIASES[0]
                        and position + 3 == len(parts)
                        and re.fullmatch(r"[0-9a-f]{40}", parts[position + 2])
                    ):
                        name = _ALIASES[1]
                        break
                    return False
            if name != _ALIASES[1] and not local:
                return False
        return fnmatch.fnmatch(name, pattern)

    def __getattr__(self, name):
        return getattr(fnmatch, name)


_MATCHER = _CheckpointMatcher()


def install() -> bool:
    """Retain the upstream loader and normalize only the audited mirror identities."""
    global _config_loader
    version = Version(metadata.version("transformers"))
    if not Version("5.16.1") <= version < Version("5.21.0"):
        return False
    if op_disabled(_OP):
        return False
    auto = import_module("transformers.models.auto.tokenization_auto")
    patterns = getattr(auto, "MODEL_IDS_TO_TOKENIZERS_BACKEND", None)
    if (
        type(patterns) is not list
        or any(type(pattern) is not str for pattern in patterns)
        or _UPSTREAM_PATTERN not in patterns
    ):
        raise RuntimeError("Transformers tokenizer checkpoint allowlist drift")
    if auto.fnmatch is not fnmatch and auto.fnmatch is not _MATCHER:
        raise RuntimeError("Transformers tokenizer checkpoint matcher changed owner")
    original = auto.get_tokenizer_config
    if _config_loader is not None:
        if original is not _config_loader[1]:
            raise RuntimeError("Transformers tokenizer config reader changed owner")
    elif (
        getattr(original, "__module__", None) != auto.__name__
        or getattr(original, "__qualname__", None) != "get_tokenizer_config"
        or hasattr(original, "__wrapped__")
    ):
        raise RuntimeError("Transformers tokenizer config reader changed owner")
    missing = [alias for alias in _ALIASES if alias not in patterns]
    registry.register(
        op=_OP,
        impl="upstream-checkpoint-aliases",
        target="transformers.models.auto.tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND",
        mechanism=registry.MECH_SEAM,
        source=__name__,
        detail="Exact Hygon 70B W8A8 effective tokenizer directory, including cwd and subfolder, independent of config identity; local provenance retained before case folding; AutoTokenizer unchanged",
    )
    if _config_loader is None:
        @wraps(original)
        def read_config(pretrained_model_name_or_path, *args, **kwargs):
            _tokenizer_checkpoint.set(None)
            config = original(pretrained_model_name_or_path, *args, **kwargs)
            subfolder = kwargs.get("subfolder") or ""
            name = str(pretrained_model_name_or_path) if posixpath.normpath(str(subfolder)) == "." else ""
            try:
                directory = Path(pretrained_model_name_or_path)
                local = directory.is_dir()
                if local:
                    directory = directory / subfolder
                    name = directory.absolute().as_posix()
                    local = directory.is_dir()
            except OSError:
                local = False
            _tokenizer_checkpoint.set((name, local))
            return config

        _config_loader = original, read_config
        auto.get_tokenizer_config = read_config
    patterns.extend(missing)
    auto.fnmatch = _MATCHER
    return bool(missing)
