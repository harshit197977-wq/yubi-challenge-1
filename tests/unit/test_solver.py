"""Unit tests for Decimal YTM solver (Newton, Brent fallback, and error paths)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from tests.tolerances import DECIMAL_YTM_FTOL
from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.enums import BDC, CouponType, DayCount, SolverStatus
from yubi_bond.exceptions import SolverError
from yubi_bond.ref.decimal_ctx import pricing_context
from yubi_bond.ref.pricing import dirty_from_yield
from yubi_bond.ref.solver import brent, solve_ytm
from yubi_bond.schedule import build_schedule


def test_brent_and_solve_ytm_accuracy() -> None:
    cfg = EngineConfig()
    with pricing_context(cfg.decimal_prec):
        root, iters = brent(lambda x: x * x - Decimal("2"), Decimal("1"), Decimal("2"), cfg)
        assert abs(root * root - Decimal("2")) <= DECIMAL_YTM_FTOL
        assert iters <= cfg.brent_max_iter

    cal = Calendar()
    ts = BondTermSheet(
        isin="YB6000000001",
        ccy="USD",
        face=Decimal("1000"),
        issue=date(2025, 1, 15),
        maturity=date(2035, 1, 15),
        coupon_type=CouponType.FIXED,
        rate=Decimal("0.05"),
        freq=2,
        day_count=DayCount.ACT_ACT_ICMA,
        bdc=BDC.UNADJUSTED,
    )
    periods = build_schedule(ts, cal)
    flows = build_cashflows(ts, periods)
    view = settlement_view(ts, flows, periods, date(2026, 3, 1))

    for y_true in (Decimal("-0.03"), Decimal("0"), Decimal("0.05"), Decimal("0.45")):
        p_target = dirty_from_yield(view, y_true, ts.freq)
        y_sol, meta = solve_ytm(view, p_target, ts.freq, Decimal("0.05"), cfg, isin=ts.isin)
        assert y_sol is not None
        assert meta.residual <= DECIMAL_YTM_FTOL
        with pricing_context(cfg.decimal_prec):
            assert abs(y_sol - y_true) <= Decimal("1E-35")

    # Force Brent fallback
    y_b, meta_b = solve_ytm(
        view,
        dirty_from_yield(view, Decimal("0.18"), ts.freq),
        ts.freq,
        Decimal("0.05"),
        EngineConfig(newton_max_iter=1),
        isin=ts.isin,
    )
    assert y_b is not None
    assert meta_b.status == SolverStatus.CONVERGED_BRENT
    assert meta_b.used_fallback is True

    # Non-positive target raises SolverError
    with pytest.raises(SolverError):
        solve_ytm(view, Decimal("0"), ts.freq, Decimal("0.05"), cfg, isin=ts.isin)
