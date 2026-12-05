"""Unit tests for index-anchored schedules, EOM rolling, and stub validation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bond.calendars import Calendar
from yubi_bond.contracts.termsheet import BondTermSheet, Lag
from yubi_bond.enums import BDC, CouponType, DayCount, StubType
from yubi_bond.exceptions import ScheduleError
from yubi_bond.schedule import add_months, build_schedule


def test_add_months_no_31st_drift_and_eom() -> None:
    anchor = date(2025, 1, 31)
    assert add_months(anchor, 1, eom=False) == date(2025, 2, 28)
    assert add_months(anchor, 2, eom=False) == date(2025, 3, 31)
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2023, 2, 28), 12, eom=True) == date(2024, 2, 29)


def test_schedule_stubs_first_coupon_and_lags() -> None:
    cal = Calendar()
    ts = BondTermSheet(
        isin="YB3000000001",
        ccy="USD",
        face=Decimal("1000"),
        issue=date(2025, 3, 1),
        first_coupon=date(2025, 5, 15),
        maturity=date(2026, 11, 15),
        coupon_type=CouponType.FIXED,
        rate=Decimal("0.05"),
        freq=2,
        day_count=DayCount.ACT_ACT_ICMA,
        bdc=BDC.FOLLOWING,
        stub=StubType.SHORT_FIRST,
        lag=Lag(ex_div_days=5, payment_lag_days=2),
    )
    periods = build_schedule(ts, cal)
    assert periods[0].is_stub is True
    assert periods[0].accrual_end == date(2025, 5, 15)
    assert periods[0].ex_date is not None and periods[0].ex_date < periods[0].accrual_end
    assert periods[0].payment_date > periods[0].accrual_end

    # Wrong first_coupon raises ScheduleError
    ts_bad_fc = ts.model_copy(update={"first_coupon": date(2025, 6, 15)})
    with pytest.raises(ScheduleError):
        build_schedule(ts_bad_fc, cal)
