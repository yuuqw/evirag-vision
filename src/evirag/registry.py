"""Model registry: lazy loading, unload, load errors and memory measurement.

Every heavy model is registered as a *loader* (a zero-argument function). Nothing
is loaded until a component is first used; the registry then keeps the instance,
records how long the load took and how RAM / GPU memory changed, and remembers a
failed load (with the model name) so the UI can show it. ``unload`` drops the
instance, runs the garbage collector and empties the CUDA cache.

``LazyModel`` is the proxy placed in ``Components``: the pipeline calls
``proxy.score(...)`` as usual and the first call triggers the load.

torch and psutil are imported lazily so the package stays importable on a bare
CPU box; when they are missing the memory fields are ``None``.
"""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

MIB = 1024 * 1024


# --------------------------------------------------------------------------- memory


def _torch_cuda():
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    return torch if torch.cuda.is_available() else None


def memory_snapshot() -> dict[str, float | None]:
    """Process RSS and CUDA tensor memory, in MiB (``None`` when not measurable).

    ``gpu_peak_allocated_mib`` is the peak since the last ``reset_peak_memory``.
    """
    out: dict[str, float | None] = {
        "ram_rss_mib": None,
        "gpu_allocated_mib": None,
        "gpu_reserved_mib": None,
        "gpu_peak_allocated_mib": None,
    }
    try:
        import psutil

        out["ram_rss_mib"] = round(psutil.Process().memory_info().rss / MIB, 2)
    except ImportError:  # pragma: no cover
        pass
    torch = _torch_cuda()
    if torch is not None:
        out["gpu_allocated_mib"] = round(torch.cuda.memory_allocated() / MIB, 2)
        out["gpu_reserved_mib"] = round(torch.cuda.memory_reserved() / MIB, 2)
        out["gpu_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / MIB, 2)
    return out


def reset_peak_memory() -> None:
    torch = _torch_cuda()
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()


def free_memory() -> None:
    gc.collect()
    torch = _torch_cuda()
    if torch is not None:
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- registry


class ModelLoadError(RuntimeError):
    """Raised when a registered model fails to load; carries the model name."""

    def __init__(self, name: str, cause: BaseException):
        super().__init__(f"could not load model '{name}': {type(cause).__name__}: {cause}")
        self.name = name
        self.cause = cause


@dataclass
class LoadRecord:
    name: str
    model_id: str
    status: str = "registered"  # registered | loaded | failed | unloaded
    load_count: int = 0
    load_seconds: float | None = None
    ram_before_mib: float | None = None
    ram_after_mib: float | None = None
    gpu_before_mib: float | None = None
    gpu_after_mib: float | None = None
    error: str | None = None


class ModelRegistry:
    """Thread-safe lazy registry. One instance per name."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._loaders: dict[str, Callable[[], Any]] = {}
        self._instances: dict[str, Any] = {}
        self._records: dict[str, LoadRecord] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ registration

    def register(self, name: str, loader: Callable[[], Any], model_id: str = "") -> None:
        with self._lock:
            if name in self._loaders:
                raise ValueError(f"model '{name}' is already registered")
            self._loaders[name] = loader
            self._records[name] = LoadRecord(name, model_id)

    def names(self) -> list[str]:
        return list(self._loaders)

    def is_loaded(self, name: str) -> bool:
        return name in self._instances

    # ------------------------------------------------------------------ load / unload

    def get(self, name: str) -> Any:
        if name in self._instances:  # fast path, no lock
            return self._instances[name]
        with self._lock:
            if name in self._instances:
                return self._instances[name]
            if name not in self._loaders:
                raise KeyError(f"model '{name}' is not registered")
            rec = self._records[name]
            before = memory_snapshot()
            t0 = time.perf_counter()
            try:
                instance = self._loaders[name]()
            except Exception as exc:  # recorded, then re-raised with the model name
                rec.status, rec.error = "failed", f"{type(exc).__name__}: {exc}"
                free_memory()
                raise ModelLoadError(name, exc) from exc
            after = memory_snapshot()
            rec.status, rec.error = "loaded", None
            rec.load_count += 1
            rec.load_seconds = round(time.perf_counter() - t0, 3)
            rec.ram_before_mib, rec.ram_after_mib = before["ram_rss_mib"], after["ram_rss_mib"]
            rec.gpu_before_mib, rec.gpu_after_mib = before["gpu_allocated_mib"], after["gpu_allocated_mib"]
            self._instances[name] = instance
            return instance

    def preload(self, names: list[str]) -> None:
        for name in names:
            self.get(name)

    def unload(self, name: str) -> bool:
        with self._lock:
            instance = self._instances.pop(name, None)
            if instance is None:
                return False
            del instance
            self._records[name].status = "unloaded"
        free_memory()
        return True

    def unload_all(self) -> list[str]:
        return [name for name in list(self._instances) if self.unload(name)]

    # ------------------------------------------------------------------ reporting

    def status(self) -> list[dict[str, Any]]:
        return [asdict(rec) for rec in self._records.values()]


class LazyModel:
    """Proxy that loads ``name`` from ``registry`` on first attribute access."""

    def __init__(self, registry: ModelRegistry, name: str):
        object.__setattr__(self, "_registry", registry)
        object.__setattr__(self, "_name", name)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._registry.get(self._name), attr)

    def __repr__(self) -> str:
        state = "loaded" if self._registry.is_loaded(self._name) else "not loaded"
        return f"LazyModel({self._name!r}, {state})"


__all__ = [
    "LazyModel",
    "LoadRecord",
    "ModelLoadError",
    "ModelRegistry",
    "free_memory",
    "memory_snapshot",
    "reset_peak_memory",
]
