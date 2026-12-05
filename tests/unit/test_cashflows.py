"""Unit tests for cash flow generation, amortization, step-ups, and redemption."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, rate_on
from yubi_bond.contracts.termsheet import AmortStep, BondTermSheet, RateStep
from yubi_bond.enums import BDC, CouponType, DayCount
from yubi_bond.exceptions import ScheduleError
from yubi_bond.ref.decimal_ctx import pricing_context
from yubi_bond.schedule import build_schedule


def test_cashflows_equal_amortization_and_redemption() -> None:
    cal = Calendar()
    ts = BondTermSheet(
        isin="YB4000000001",
        ccy="USD",
        face=Decimal("1000"),
        issue=date(2025, 1, 15),
        maturity=date(2028, 1, 15),
        coupon_type=CouponType.FIXED,
        rate=Decimal("0.06"),
        freq=1,
        day_count=DayCount.THIRTY_360_US,
        bdc=BDC.UNADJUSTED,
        amort=(
            AmortStep(date=date(2026, 1, 15), pct_of_face=Decimal("30")),
            AmortStep(date=date(2027, 1, 15), pct_of_face=Decimal("30")),
        ),
        redemption=Decimal("102"),
    )
    periods = build_schedule(ts, cal)
    flows = build_cashflows(ts, periods)
    assert flows[0].notional_outstanding == Decimal("1000")
    assert flows[1].notional_outstanding == Decimal("700")
    assert flows[2].notional_outstanding == Decimal("400")
    assert flows[0].principal == Decimal("300")
    assert flows[2].principal == Decimal("408")  # 400 * 102 / 100
    with pricing_context(50):
        assert flows[0].coupon == Decimal("60")
        assert flows[1].coupon == Decimal("42")
        assert flows[2].coupon == Decimal("24")


def test_rate_on_step_and_off_grid_amort_error() -> None:
    cal = Calendar()
    ts = BondTermSheet(
        isin="YB4000000002",
        ccy="USD",
        face=Decimal("1000"),
        issue=date(2025, 1, 1),
        maturity=date(2027, 1, 1),
        coupon_type=CouponType.STEP,
        rate=Decimal("0.02"),
        steps=(
            RateStep(start=date(2025, 6, 1), rate=Decimal("0.04")),
            RateStep(start=date(2026, 6, 1), rate=Decimal("0.06")),
        ),
        freq=1,
        day_count=DayCount.ACT_365F,
        bdc=BDC.UNADJUSTED,
    )
    assert rate_on(ts, date(2025, 1, 1)) == Decimal("0.02")
    assert rate_on(ts, date(2025, 6, 1)) == Decimal("0.04")
    assert rate_on(ts, date(2026, 7, 1)) == Decimal("0.06")

    ts_bad = ts.model_copy(update={"amort": (AmortStep(date=date(2025, 8, 1), pct_of_face=Decimal("10")),)})
    periods = build_schedule(ts_bad, cal)
    with pytest.raises(ScheduleError):
        build_cashflows(ts_bad, periods)
