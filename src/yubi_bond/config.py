"""Immutable engine configuration and numeric/tolerance tunables."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class EngineConfig:
    seed: int = 20261205
    value_date: date = date(2026, 12, 5)
    n_sample_bonds: int = 64
    batch_size: int = 100_000
    repeats: int = 30
    decimal_prec: int = 50
    output_grid: Decimal = Decimal("1E-16")
    newton_max_iter: int = 50
    brent_max_iter: int = 200
    bracket_max_expand: int = 64
    ytm_xtol_float: float = 1e-15
    ytm_ftol_float: float = 1e-15
    ytm_ftol_decimal: Decimal = Decimal("1E-40")
    x_abs_max: float = 50.0
    max_periods: int = 2400
    parity_tol: Decimal = Decimal("1E-9")
    parity_max_dirty: Decimal = Decimal("1E5")
    cross_arch_rtol: float = 1e-13
    shocks_bp: tuple[int, ...] = (-200, -100, -50, -1, 1, 50, 100, 200)
