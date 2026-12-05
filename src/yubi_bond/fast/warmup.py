"""Build-time Numba JIT warmup helper (Phase 3 implements full kernel warmup)."""

from __future__ import annotations

from dataclasses import dataclass

from yubi_bond.config import EngineConfig


@dataclass(frozen=True, slots=True)
class WarmupStats:
    compile_ms: float
    n_kernels: int


def warmup(cfg: EngineConfig) -> WarmupStats:
    """Pre-compile Numba kernels under generic CPU settings."""
    _ = cfg
    return WarmupStats(compile_ms=0.0, n_kernels=0)
