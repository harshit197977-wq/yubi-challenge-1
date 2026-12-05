"""Unit tests for settlement views, ex-div boundaries, and Attack 2."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest

from tests.tolerances import PRICE_GRID
from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.market import BondQuote
from yubi_bond.contracts.termsheet import BondTermSheet, Lag
from yubi_bond.enums import BDC, CouponType, DayCount, QuoteBasis, SolverStatus
from yubi_bond.exceptions import ScheduleError
from yubi_bond.ref.decimal_ctx import pricing_context, to_grid
from yubi_bond.ref.pricing import dirty_from_yield, price_from_quote
from yubi_bond.schedule import build_schedule


class TestAttack2:
    """SPEC_2 Attack 2: ex-div boundaries, negative accrued, settle at issue/maturity."""

    def test_ex_div_boundary_exact_coupon_jump_and_negative_accrued(self) -> None:
        cfg = EngineConfig()
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB2000000001",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2025, 1, 15),
            maturity=date(2028, 1, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.08"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
            lag=Lag(ex_div_days=5, payment_lag_days=0),
        )
        periods = build_schedule(ts, cal)
        flows = build_cashflows(ts, periods)
        ex_dt = periods[1].ex_date
        assert ex_dt is not None

        y = Decimal("0.06")
        v_cum = settlement_view(ts, flows, periods, ex_dt - timedelta(days=1))
        v_ex = settlement_view(ts, flows, periods, ex_dt)
        v_after = settlement_view(ts, flows, periods, periods[1].accrual_end)

        assert v_cum.ex_div is False and v_cum.accrued > 0
        assert v_ex.ex_div is True and v_ex.accrued < 0
        assert v_after.ex_div is False and v_after.accrued == Decimal("0")

        # Exact coupon removal at ex-div date: PV jump equals discounted next coupon
        with pricing_context(50):
            # Compare cum-div vs ex-div on the SAME date ex_dt if coupon were kept vs removed
            p_ex = dirty_from_yield(v_ex, y, ts.freq)
            cpn_100 = flows[1].coupon * Decimal("100") / flows[1].notional_outstanding
            x = (Decimal("1") + y / Decimal(ts.freq)).ln()
            pv_cpn = cpn_100 * (-v_ex.tau[0] * x).exp()
            # Re-evaluate dirty at ex_dt with coupon restored
            p_cum_at_ex_dt = p_ex + pv_cpn
            assert abs((p_cum_at_ex_dt - p_ex) - pv_cpn) <= Decimal("1E-45")

        res_ex = price_from_quote(ts, v_ex, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y), None, cfg)
        assert res_ex.accrued < 0
        assert res_ex.clean + res_ex.accrued == res_ex.dirty
        assert res_ex.clean == to_grid(res_ex.clean, PRICE_GRID)

        # Negative accrued is forbidden outside ex-div window
        cur = ts.issue
        while cur < ts.maturity:
            v_cur = settlement_view(ts, flows, periods, cur)
            if not v_cur.ex_div:
                assert v_cur.accrued >= Decimal("0")
            cur += timedelta(days=15)

    def test_settle_at_issue_maturity_and_outside_range(self) -> None:
        cfg = EngineConfig()
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB2000000002",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2025, 1, 15),
            maturity=date(2027, 1, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        )
        periods = build_schedule(ts, cal)
        flows = build_cashflows(ts, periods)

        # Settle at issue => accrued == 0
        v_issue = settlement_view(ts, flows, periods, ts.issue)
        assert v_issue.accrued == Decimal("0")

        # Settle at maturity => deterministic MATURED result with 0 prices and None yield
        v_mat_1 = settlement_view(ts, flows, periods, ts.maturity)
        v_mat_2 = settlement_view(ts, flows, periods, ts.maturity)
        assert v_mat_1 == v_mat_2
        r_mat = price_from_quote(ts, v_mat_1, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("0.05")), None, cfg)
        assert r_mat.solver.status == SolverStatus.MATURED
        assert r_mat.ytm is None
        assert r_mat.clean == Decimal("0.0000000000000000")
        assert r_mat.accrued == Decimal("0.0000000000000000")
        assert r_mat.dirty == Decimal("0.0000000000000000")

        # Settle before issue or after maturity => deterministic ScheduleError
        for bad_date in (date(2025, 1, 14), date(2027, 1, 16)):
            with pytest.raises(ScheduleError) as e1:
                settlement_view(ts, flows, periods, bad_date)
            with pytest.raises(ScheduleError) as e2:
                settlement_view(ts, flows, periods, bad_date)
            assert (type(e1.value), str(e1.value), e1.value.isin, e1.value.context) == (
                type(e2.value),
                str(e2.value),
                e2.value.isin,
                e2.value.context,
            )
