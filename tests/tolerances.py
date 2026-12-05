"""Centralized tolerance constants audited across the verification suite."""

from __future__ import annotations

from decimal import Decimal

from yubi_bond.ref.decimal_ctx import pricing_context

PRICE_GRID = Decimal("1E-16")
DECIMAL_ADDITIVITY_TOL = Decimal("1E-48")
with pricing_context(50):
    THIRTY_360_BOUND = Decimal(3) / Decimal(360)

PARITY_TOL = Decimal("1E-9")
PARITY_MAX_DIRTY = Decimal("1E5")
CROSS_ARCH_RTOL = 1e-13

DECIMAL_YTM_FTOL = Decimal("1E-40")
DECIMAL_ROUNDTRIP_PRICE_TOL = Decimal("1E-16")

FLOAT_CLEAN_ACC_DIRTY_TOL = 4e-14
FLOAT_PAR_TOL = 1e-11
FLOAT_ROUNDTRIP_PRICE_TOL = 1e-10
FLOAT_GREEKS_RTOL = 1e-9

ORACLE_PRICE_TOL = Decimal("1E-16")
FD_CONVEXITY_RTOL = Decimal("1E-6")
