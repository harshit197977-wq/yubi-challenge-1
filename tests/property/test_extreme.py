"""Adversarial extreme regime tests covering SPEC_2 Attack 3."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math

import numpy as np
import pytest

from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.market import BondQuote, MarketSnapshot
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.curves import DiscountCurve
from yubi_bond.engine import prepare, price_fast, price_reference, to_results
from yubi_bond.enums import BDC, CouponType, DayCount, QuoteBasis, SolverStatus
from yubi_bond.exceptions import PrecisionError, ScheduleError, SolverError
from yubi_bond.parity import check_parity
from yubi_bond.fast.packing import pack
from yubi_bond.ref.pricing import price_from_quote
from yubi_bond.schedule import add_months, build_schedule


class TestAttack3:
    """SPEC_2 Attack 3: 50-100Y bonds, zeros, y -> -freq, Brent fallback, max_periods, dirty > 1e5."""

    @pytest.mark.parametrize("years,freq", [(50, 2), (100, 12)])
    def test_ultra_long_50_to_100y_and_zero_coupon(self, years: int, freq: int) -> None:
        cfg = EngineConfig()
        issue = date(2026, 12, 5)
        maturity = add_months(issue, years * 12, eom=False)
        ts = BondTermSheet(
            isin="YB8000000001",
            ccy="USD",
            face=Decimal("1000"),
            issue=issue,
            maturity=maturity,
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.04"),
            freq=freq,
            day_count=DayCount.THIRTY_360_US,
            bdc=BDC.UNADJUSTED,
        )
        ts_zero = BondTermSheet(
            isin="YB8000000002",
            ccy="USD",
            face=Decimal("1000"),
            issue=issue,
            maturity=maturity,
            coupon_type=CouponType.ZERO,
            rate=Decimal("0"),
            freq=freq,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        )
        quotes = (
            BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("0.001")),
            BondQuote(isin=ts_zero.isin, basis=QuoteBasis.YIELD, value=Decimal("-0.001")),
        )
        curve = YieldCurve(
            as_of=issue,
            pillars_t=(Decimal("1"), Decimal("30")),
            zero_rates=(Decimal("0.04"), Decimal("0.04")),
        )
        market = MarketSnapshot(value_date=issue, quotes=quotes, curve=curve)
        bonds = prepare((ts, ts_zero), market, cfg)
        ref = price_reference(bonds, market, cfg)
        dc = DiscountCurve(curve)
        batch = pack([b.view for b in bonds], [b.terms for b in bonds], [b.quote for b in bonds], dc, issue)
        arr = price_fast(batch, cfg)
        assert not np.any(np.isnan(arr.dirty))
        assert not np.any(np.isinf(arr.dirty))
        fast = to_results(batch, arr, cfg)
        chk = check_parity(ref, fast, cfg, raise_on_fail=True)
        assert chk.passed is True

    @pytest.mark.parametrize("eps_str", ["1E-3", "1E-6"])
    def test_yield_near_minus_freq_and_dirty_above_1e5_parity(self, eps_str: str) -> None:
        cfg = EngineConfig()
        issue = date(2025, 1, 15)
        maturity = date(2026, 7, 15)  # 1 remaining period from 2026-01-15 so dirty in (1e5, 1e12)
        freq = 2
        y_near = Decimal(-freq) + Decimal(eps_str)
        ts = BondTermSheet(
            isin="YB8000000003",
            ccy="USD",
            face=Decimal("1000"),
            issue=issue,
            maturity=maturity,
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=freq,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        )
        settle = date(2026, 1, 15)
        quote = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y_near)
        curve = YieldCurve(
            as_of=settle,
            pillars_t=(Decimal("1"), Decimal("5")),
            zero_rates=(Decimal("0.04"), Decimal("0.04")),
        )
        market = MarketSnapshot(value_date=settle, quotes=(quote,), curve=curve)
        bonds = prepare((ts,), market, cfg)
        dc = DiscountCurve(curve)
        batch = pack([bonds[0].view], [ts], [quote], dc, settle)

        ref = price_reference(bonds, market, cfg)
        assert ref[0].dirty > cfg.parity_max_dirty
        arr = price_fast(batch, cfg)
        assert math.isfinite(float(arr.dirty[0]))
        fast = to_results(batch, arr, cfg)
        # dirty > parity_max_dirty=1e5 triggers relative 1e-13 parity gate
        chk = check_parity(ref, fast, cfg, raise_on_fail=True)
        assert chk.passed is True

        # Multi-year bond at y = -freq + 1e-6 exceeds 1e12 grid ceiling -> typed PrecisionError
        ts_long = ts.model_copy(update={"maturity": date(2030, 1, 15)})
        mkt_long = MarketSnapshot(value_date=settle, quotes=(quote,), curve=curve)
        bonds_long = prepare((ts_long,), mkt_long, cfg)
        if eps_str == "1E-6":
            with pytest.raises(PrecisionError):
                price_reference(bonds_long, mkt_long, cfg)

    def test_x_abs_max_rejected_and_brent_fallback_asserted(self) -> None:
        cfg = EngineConfig()
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB8000000004",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2025, 1, 15),
            maturity=date(2030, 1, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        )
        p = build_schedule(ts, cal)
        f = build_cashflows(ts, p)
        v = settlement_view(ts, f, p, date(2026, 1, 15))

        # |x| > 50 raises SolverError
        y_huge = Decimal("1E30")
        with pytest.raises(SolverError):
            price_from_quote(ts, v, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y_huge), None, cfg)

        # y <= -freq raises SolverError
        with pytest.raises(SolverError):
            price_from_quote(ts, v, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("-2")), None, cfg)

        # Force Newton failure -> Brent fallback asserted on both Decimal & Numba
        cfg_brent = EngineConfig(newton_max_iter=1)
        q_clean = BondQuote(isin=ts.isin, basis=QuoteBasis.CLEAN, value=Decimal("70"))
        res_dec = price_from_quote(ts, v, q_clean, None, cfg_brent)
        assert res_dec.solver.status == SolverStatus.CONVERGED_BRENT
        assert res_dec.solver.used_fallback is True

        dc = DiscountCurve(
            YieldCurve(as_of=date(2026, 1, 15), pillars_t=(Decimal("1"),), zero_rates=(Decimal("0.04"),))
        )
        batch = pack([v], [ts], [q_clean], dc, date(2026, 1, 15))
        arr = price_fast(batch, cfg_brent)
        res_fast = to_results(batch, arr, cfg_brent)[0]
        assert res_fast.solver.status == SolverStatus.CONVERGED_BRENT
        assert res_fast.solver.used_fallback is True

    def test_max_periods_2400_accepted_and_2401_rejected(self) -> None:
        cal = Calendar()
        issue = date(2025, 1, 15)
        ts_2400 = BondTermSheet(
            isin="YB8000000005",
            ccy="USD",
            face=Decimal("1000"),
            issue=issue,
            maturity=add_months(issue, 2400, eom=False),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.04"),
            freq=12,
            day_count=DayCount.THIRTY_360_US,
            bdc=BDC.UNADJUSTED,
        )
        periods_2400 = build_schedule(ts_2400, cal, max_periods=2400)
        assert len(periods_2400) == 2400

        ts_2401 = BondTermSheet(
            isin="YB8000000006",
            ccy="USD",
            face=Decimal("1000"),
            issue=issue,
            maturity=add_months(issue, 2401, eom=False),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.04"),
            freq=12,
            day_count=DayCount.THIRTY_360_US,
            bdc=BDC.UNADJUSTED,
        )
        with pytest.raises(ScheduleError):
            build_schedule(ts_2401, cal, max_periods=2400)
