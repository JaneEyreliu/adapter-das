"""Framework-free publication of explicitly selected all-to-all providers."""

from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class All2AllProvider:
    manager: str
    communicator: str | None

_lock = RLock()
_providers = {}


def register_all2all_backend(name, manager_path, *, communicator_path=None):
    if not isinstance(name, str) or not name or not isinstance(manager_path, str):
        raise ValueError("An all-to-all provider requires a name and qualified class")
    if "." not in manager_path or ":" in manager_path:
        raise ValueError("An all-to-all manager must use a dotted qualified class")
    if communicator_path is not None and (
        not isinstance(communicator_path, str)
        or "." not in communicator_path or ":" in communicator_path
    ):
        raise ValueError("An all-to-all communicator must use a dotted qualified class")
    provider = All2AllProvider(manager_path, communicator_path)
    with _lock:
        existing = _providers.get(name)
        if existing is not None and existing != provider:
            raise RuntimeError(f"All-to-all backend {name!r} already has another owner")
        _providers[name] = provider


def get_all2all_manager_cls(name):
    with _lock:
        provider = _providers.get(name)
        return None if provider is None else provider.manager


def get_communicator_cls(name):
    with _lock:
        provider = _providers.get(name)
        return None if provider is None else provider.communicator
