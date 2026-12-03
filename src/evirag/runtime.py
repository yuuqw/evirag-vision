"""Device / dtype helpers and small utilities shared by the model wrappers.

Imports torch lazily so the core package stays importable on a CPU dev box.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def resolve_device(preference: str = "auto") -> str:
    import torch

    if preference == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime.device=cuda but no GPU is available")
    return preference


def resolve_dtype(name: str, device: str) -> Any:
    """fp16/bf16 only make sense on GPU; on CPU always use fp32."""
    import torch

    if device == "cpu":
        return torch.float32
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def move_inputs(inputs: Any, device: str, float_dtype: Any = None) -> dict[str, Any]:
    """Move a processor's BatchFeature/dict to ``device``; cast float tensors to ``float_dtype``."""
    out = {}
    for key, value in dict(inputs).items():
        if hasattr(value, "to"):
            if float_dtype is not None and value.is_floating_point():
                value = value.to(device=device, dtype=float_dtype)
            else:
                value = value.to(device)
        out[key] = value
    return out


def batched(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


class Timer:
    """Collects wall-clock milliseconds per named step."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        self._start = time.perf_counter()

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0

    def total(self) -> dict[str, float]:
        out = {k: round(v, 2) for k, v in self.ms.items()}
        out["total"] = round((time.perf_counter() - self._start) * 1000.0, 2)
        return out
