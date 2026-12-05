"""Decimal reference pricing, solver, and risk oracle."""

from __future__ import annotations

from yubi_bond.ref.decimal_ctx import make_context, pricing_context, to_grid
from yubi_bond.ref.pricing import dirty_from_curve, dirty_from_yield, price_from_quote, pv_vector
from yubi_bond.ref.risk import RiskMeasures, delta_price_exact, risk_measures
from yubi_bond.ref.solver import brent, solve_x, solve_ytm

__all__ = [
    "RiskMeasures",
    "brent",
    "delta_price_exact",
    "dirty_from_curve",
    "dirty_from_yield",
    "make_context",
    "price_from_quote",
    "pricing_context",
    "pv_vector",
    "risk_measures",
    "solve_x",
    "solve_ytm",
    "to_grid",
]
