"""Numba JIT fast-path kernels and CSR batch packing."""

from __future__ import annotations

from yubi_bond.fast.curve import curve_price_batch, interp_log_df
from yubi_bond.fast.elasticity import demand_grid_kernel, shock_grid_kernel
from yubi_bond.fast.kernels import logsumexp_moments, price_batch_kernel, price_one, risk_batch_kernel
from yubi_bond.fast.packing import PackedBatch, pack, replicate
from yubi_bond.fast.solver import brent_one, newton_one, solve_batch
from yubi_bond.fast.warmup import WarmupStats, warmup

__all__ = [
    "PackedBatch",
    "WarmupStats",
    "brent_one",
    "curve_price_batch",
    "demand_grid_kernel",
    "interp_log_df",
    "logsumexp_moments",
    "newton_one",
    "pack",
    "price_batch_kernel",
    "price_one",
    "replicate",
    "risk_batch_kernel",
    "shock_grid_kernel",
    "solve_batch",
    "warmup",
]
