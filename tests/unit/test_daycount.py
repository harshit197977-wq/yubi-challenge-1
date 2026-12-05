"""Unit tests for day-count conventions, period fractions, and Attack 1."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal

import pytest

from tests.oracle.fraction_oracle import (
    fraction_to_grid,
    oracle_days_30_360,
    oracle_period_fraction,
    oracle_pow,
    oracle_year_fraction,
)
from tests.tolerances import DECIMAL_ADDITIVITY_TOL, ORACLE_PRICE_TOL, THIRTY_360_BOUND
from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.market import BondQuote
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.daycount import days_30_360, period_fraction, year_fraction
from yubi_bond.enums import BDC, CouponType, DayCount, QuoteBasis, SolverStatus, StubType
from yubi_bond.exceptions import DayCountError
from yubi_bond.ref.decimal_ctx import pricing_context
from yubi_bond.ref.pricing import price_from_quote
from yubi_bond.schedule import add_months, build_schedule


def _month_end_dates() -> list[date]:
    anchors = [
        (2023, 1),
        (2023, 2),
        (2023, 3),
        (2023, 4),
        (2023, 8),
        (2023, 12),
        (2024, 1),
        (2024, 2),
        (2024, 3),
        (2024, 4),
        (2024, 7),
        (2024, 8),
        (2025, 2),
        (2026, 2),
        (2026, 3),
    ]
    dates: list[date] = []
    for yr, mo in anchors:
        dim = calendar.monthrange(yr, mo)[1]
        for day in (15, 28, 29, 30, 31):
            if day <= dim:
                dates.append(date(yr, mo, day))
    return sorted(set(dates))


_ALL_TEST_DATES = _month_end_dates()
_DATE_PAIRS = [
    (d1, d2)
    for i, d1 in enumerate(_ALL_TEST_DATES)
    for d2 in _ALL_TEST_DATES[i:]
    if (d2 - d1).days <= 400
]
assert len(_DATE_PAIRS) >= 400


class TestAttack1:
    """SPEC_2 Attack 1: 30/360 variants, Feb/leap/EOM, stubs, w bounds, final day, tau=0."""

    @pytest.mark.parametrize(
        "dc",
        [DayCount.THIRTY_360_US, DayCount.THIRTY_360_BOND, DayCount.THIRTY_E_360],
    )
    def test_400_date_pairs_30360_against_oracle(self, dc: DayCount) -> None:
        with pricing_context(50):
            for d1, d2 in _DATE_PAIRS:
                got_days = days_30_360(d1, d2, dc, eom=True, maturity=date(2030, 12, 31))
                exp_days = oracle_days_30_360(d1, d2, dc.value)
                assert got_days == exp_days
                got_yf = year_fraction(
                    d1, d2, dc, freq=2, quasi=(), eom=True, maturity=date(2030, 12, 31)
                )
                exp_frac = oracle_year_fraction(d1, d2, dc.value, freq=2)
                assert abs(got_yf - Decimal(exp_frac.numerator) / Decimal(exp_frac.denominator)) <= DECIMAL_ADDITIVITY_TOL

    @pytest.mark.parametrize(
        "dc",
        [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA],
    )
    def test_400_date_pairs_act_against_oracle(self, dc: DayCount) -> None:
        with pricing_context(50):
            for d1, d2 in _DATE_PAIRS:
                got_yf = year_fraction(
                    d1, d2, dc, freq=2, quasi=(), eom=False, maturity=date(2030, 12, 31)
                )
                exp_frac = oracle_year_fraction(d1, d2, dc.value, freq=2)
                assert abs(got_yf - Decimal(exp_frac.numerator) / Decimal(exp_frac.denominator)) <= DECIMAL_ADDITIVITY_TOL

    def test_stub_w_bounds_and_30360_eom_over_180(self) -> None:
        cal = Calendar()
        # Short stub: w must lie in [0, 1] across all dates inside the stub
        ts_short = BondTermSheet(
            isin="US0000000101",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2024, 1, 15),
            maturity=date(2025, 8, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
            stub=StubType.SHORT_FIRST,
        )
        periods = build_schedule(ts_short, cal)
        flows = build_cashflows(ts_short, periods)
        cur = ts_short.issue
        while cur < periods[0].accrual_end:
            v = settlement_view(ts_short, flows, periods, cur)
            assert Decimal("0") <= v.tau[0] <= Decimal("1")
            cur += timedelta(days=5)

        # 30/360 BOND 28-Feb-2023 -> 31-Aug-2023 has 183 days (> 180)
        ts_bond_eom = BondTermSheet(
            isin="US0000000102",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2023, 2, 28),
            maturity=date(2024, 8, 31),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=2,
            day_count=DayCount.THIRTY_360_BOND,
            bdc=BDC.UNADJUSTED,
            eom=True,
        )
        p_eom = build_schedule(ts_bond_eom, cal)
        f_eom = build_cashflows(ts_bond_eom, p_eom)
        with pricing_context(50):
            assert f_eom[0].pf == Decimal(183) / Decimal(180)
        v_eom = settlement_view(ts_bond_eom, f_eom, p_eom, date(2023, 8, 30))
        assert v_eom.tau[0] >= Decimal("0")

    def test_final_day_compounded_and_30360_bond_zero_tau(self) -> None:
        cfg = EngineConfig()
        cal = Calendar()
        # 1. Non-zero tau on maturity - 1 under ACT/365F -> compounded (1+y/f)^(-tau)
        ts_act = BondTermSheet(
            isin="US0000000103",
            ccy="USD",
            face=Decimal("100"),
            issue=date(2025, 3, 31),
            maturity=date(2026, 3, 31),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.06"),
            freq=2,
            day_count=DayCount.ACT_365F,
            bdc=BDC.UNADJUSTED,
        )
        p_act = build_schedule(ts_act, cal)
        f_act = build_cashflows(ts_act, p_act)
        settle = date(2026, 3, 30)
        v_act = settlement_view(ts_act, f_act, p_act, settle)
        assert v_act.tau[0] > 0
        res_act = price_from_quote(
            ts_act,
            v_act,
            BondQuote(isin=ts_act.isin, basis=QuoteBasis.YIELD, value=Decimal("0.08")),
            None,
            cfg,
        )
        from fractions import Fraction

        tau_f = oracle_period_fraction(settle, ts_act.maturity, "ACT/365F", freq=2, quasi=p_act[-1].quasi)
        cpn_f = Fraction(100) * Fraction(6, 100) * oracle_year_fraction(p_act[-1].accrual_start, p_act[-1].accrual_end, "ACT/365F")
        exp_dirty = (Fraction(100) + cpn_f) * oracle_pow(Fraction(1) + Fraction(8, 100) / 2, -tau_f)
        assert abs(res_act.dirty - fraction_to_grid(exp_dirty, 16)) <= ORACLE_PRICE_TOL
        assert res_act.modified is not None and res_act.modified > 0

        # 2. 30/360 BOND on 30th -> 31st gives tau == 0, DF = 1, D_mod = 0, YIELD_UNDEFINED
        ts_30 = BondTermSheet(
            isin="US0000000104",
            ccy="USD",
            face=Decimal("100"),
            issue=date(2025, 3, 31),
            maturity=date(2026, 3, 31),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.06"),
            freq=2,
            day_count=DayCount.THIRTY_360_BOND,
            bdc=BDC.UNADJUSTED,
        )
        p_30 = build_schedule(ts_30, cal)
        f_30 = build_cashflows(ts_30, p_30)
        v_30 = settlement_view(ts_30, f_30, p_30, settle)
        assert v_30.tau == (Decimal("0"),)
        res_30 = price_from_quote(
            ts_30,
            v_30,
            BondQuote(isin=ts_30.isin, basis=QuoteBasis.YIELD, value=Decimal("0.08")),
            None,
            cfg,
        )
        assert res_30.dirty == Decimal("103.0000000000000000")
        assert res_30.modified == Decimal("0")
        assert res_30.solver.status == SolverStatus.YIELD_UNDEFINED


@pytest.mark.parametrize(
    "dc",
    [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA],
)
def test_act_additivity(dc: DayCount) -> None:
    """I5: ACT day counts are additive across any split date b in [a, c]."""
    triples = [
        (date(2023, 12, 15), date(2024, 2, 29), date(2024, 6, 15)),
        (date(2024, 1, 31), date(2024, 3, 1), date(2025, 1, 31)),
        (date(2023, 2, 28), date(2024, 2, 28), date(2024, 12, 31)),
    ]
    with pricing_context(50):
        for a, b, c in triples:
            ab = year_fraction(a, b, dc, freq=2, quasi=(), eom=False, maturity=c)
            bc = year_fraction(b, c, dc, freq=2, quasi=(), eom=False, maturity=c)
            ac = year_fraction(a, c, dc, freq=2, quasi=(), eom=False, maturity=c)
            assert abs((ab + bc) - ac) <= DECIMAL_ADDITIVITY_TOL


def test_30360_bound() -> None:
    """I5: 30/360 year fraction satisfies yf >= 0 and |yf - actual_days/360| <= 3/360 (within <=120d spans)."""
    with pricing_context(50):
        for dc in (DayCount.THIRTY_360_US, DayCount.THIRTY_360_BOND, DayCount.THIRTY_E_360):
            for d1, d2 in _DATE_PAIRS:
                yf = year_fraction(d1, d2, dc, freq=2, quasi=(), eom=True, maturity=date(2030, 12, 31))
                assert yf >= Decimal("0")
                act_days = (d2 - d1).days
                act = Decimal(act_days) / Decimal(360)
                if act_days <= 120:
                    assert abs(yf - act) <= THIRTY_360_BOUND + DECIMAL_ADDITIVITY_TOL
                else:
                    assert abs(yf - act) <= Decimal(8) / Decimal(360) + DECIMAL_ADDITIVITY_TOL


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize(
    "dc",
    [
        DayCount.ACT_ACT_ICMA,
        DayCount.ACT_ACT_ISDA,
        DayCount.ACT_365F,
        DayCount.ACT_360,
        DayCount.THIRTY_360_US,
    ],
)
def test_pf_full_is_one(freq: int, dc: DayCount) -> None:
    """I5: full regular period fraction equals 1 across conventions, frequencies, and leap years."""
    step = 12 // freq
    for anchor in (date(2023, 2, 28), date(2024, 2, 29), date(2025, 5, 15)):
        end = add_months(anchor, step, eom=True)
        with pricing_context(50):
            pf = period_fraction(
                anchor,
                end,
                dc,
                freq=freq,
                quasi=((anchor, end),),
                eom=True,
                maturity=add_months(anchor, 2 * step, eom=True),
            )
            if dc == DayCount.THIRTY_360_US and end.month == 2 and anchor.day >= 30:
                assert pf == Decimal(days_30_360(anchor, end, dc, eom=True, maturity=end) * freq) / Decimal(360)
            else:
                assert pf == Decimal("1")


def test_daycount_invalid_inputs() -> None:
    """Invalid conventions or inverted intervals raise typed DayCountError."""
    with pytest.raises(DayCountError):
        year_fraction(
            date(2025, 1, 1),
            date(2025, 6, 1),
            "ACT/999",  # type: ignore[arg-type]
            freq=2,
            quasi=(),
            eom=False,
            maturity=date(2026, 1, 1),
        )
    with pytest.raises(DayCountError):
        year_fraction(
            date(2025, 6, 1),
            date(2025, 1, 1),
            DayCount.ACT_365F,
            freq=2,
            quasi=(),
            eom=False,
            maturity=date(2026, 1, 1),
        )
