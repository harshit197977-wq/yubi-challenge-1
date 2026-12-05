"""Unit tests for demand elasticity, clearing, shocks, and Attack 5."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import warnings

import pytest

from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.demand import Bid, DemandCurveParams
from yubi_bond.contracts.market import BondQuote
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.elasticity import analyze, arc_elasticity, clear_market, point_elasticity, quantity
from yubi_bond.enums import BDC, CouponType, DayCount, DemandModel, ElasticityRegime, QuoteBasis
from yubi_bond.exceptions import ElasticityError
from yubi_bond.ref.pricing import dirty_from_yield, price_from_quote
from yubi_bond.schedule import build_schedule


class TestAttack5:
    """SPEC_2 Attack 5: eta 0/huge, no clearing, logistic overflow saturation, tiny arc moves."""

    def _setup_bond(self):
        cfg = EngineConfig()
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB5000000001",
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
        base = price_from_quote(ts, v, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("0.05")), None, cfg)
        return cfg, ts, v, base

    def test_eta_zero_and_huge_eta(self) -> None:
        cfg, ts, v, base = self._setup_bond()

        d_zero = DemandCurveParams(
            isin=ts.isin,
            model=DemandModel.CONST_ELAST,
            q0=Decimal("1000"),
            y0=Decimal("0.05"),
            eta=Decimal("0"),
            supply_qty=Decimal("1000"),
        )
        r_zero = analyze(d_zero, v, base, ts.freq, cfg)
        assert r_zero.regime == ElasticityRegime.PERFECTLY_INELASTIC
        assert r_zero.point == Decimal("0")
        assert r_zero.clearing_y is None and r_zero.clearing_p is None

        d_huge = DemandCurveParams(
            isin=ts.isin,
            model=DemandModel.CONST_ELAST,
            q0=Decimal("1000"),
            y0=Decimal("0.05"),
            eta=Decimal("1E12"),
            supply_qty=Decimal("1100"),
        )
        r_huge = analyze(d_huge, v, base, ts.freq, cfg)
        assert r_huge.point == Decimal("-1E12")
        assert r_huge.regime in (ElasticityRegime.ELASTIC, ElasticityRegime.SATURATED)

    def test_no_clearing_never_fabricates_price(self) -> None:
        cfg, ts, v, base = self._setup_bond()

        d_log = DemandCurveParams(
            isin=ts.isin,
            model=DemandModel.LOGISTIC,
            q0=Decimal("1000"),
            y0=Decimal("0.05"),
            beta=Decimal("20"),
            q_max=Decimal("1500"),
            supply_qty=Decimal("1600"),
        )
        r_log = analyze(d_log, v, base, ts.freq, cfg)
        assert r_log.regime == ElasticityRegime.NO_CLEARING
        assert r_log.clearing_y is None and r_log.clearing_p is None

        # Undersubscribed order book -> NO_CLEARING
        d_ob = DemandCurveParams(
            isin=ts.isin,
            model=DemandModel.LOG_LINEAR,
            q0=Decimal("1000"),
            y0=Decimal("0.05"),
            beta=Decimal("10"),
            supply_qty=Decimal("5000"),
            order_book=(
                Bid(yield_=Decimal("0.04"), qty=Decimal("1000")),
                Bid(yield_=Decimal("0.05"), qty=Decimal("1500")),
            ),
        )
        y_c, p_c, reg, reason = clear_market(d_ob, v, ts.freq, cfg)
        assert y_c is None and p_c is None
        assert reg == ElasticityRegime.NO_CLEARING
        assert reason == "order_book_undersubscribed"

    def test_logistic_exponent_over_700_saturates_without_warning(self) -> None:
        cfg, ts, v, base = self._setup_bond()
        d_sat = DemandCurveParams(
            isin=ts.isin,
            model=DemandModel.LOGISTIC,
            q0=Decimal("1000"),
            y0=Decimal("0.05"),
            beta=Decimal("20000"),
            q_max=Decimal("2000"),
            supply_qty=Decimal("1500"),
            shocks=(Decimal("-5000"), Decimal("5000")),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            q_hi = quantity(d_sat, Decimal("0.50"), Decimal("50"), Decimal("100"))
            q_lo = quantity(d_sat, Decimal("-0.50"), Decimal("150"), Decimal("100"))
            assert q_hi is not None and abs(q_hi - Decimal("2000")) <= Decimal("1E-12")
            assert q_lo is None  # |ln Q| > 700 saturates cleanly
            pt = point_elasticity(d_sat, Decimal("0.50"), base.modified or Decimal("4"))
            assert pt == Decimal("0")
        assert caught == []

    def test_tiny_arc_move_falls_back_without_zero_division(self) -> None:
        cfg, ts, v, base = self._setup_bond()
        d = DemandCurveParams(
            isin=ts.isin,
            model=DemandModel.LOG_LINEAR,
            q0=Decimal("1000"),
            y0=Decimal("0.05"),
            beta=Decimal("15"),
            supply_qty=Decimal("1100"),
        )
        p0 = dirty_from_yield(v, Decimal("0.05"), ts.freq)
        p_tiny = dirty_from_yield(v, Decimal("0.05") + Decimal("1E-16"), ts.freq)
        q0 = quantity(d, Decimal("0.05"), p0, p0)
        q_tiny = quantity(d, Decimal("0.05") + Decimal("1E-16"), p_tiny, p0)
        assert q0 is not None and q_tiny is not None
        assert arc_elasticity(q0, q_tiny, p0, p_tiny) is None

        # Compare finite small move vs point elasticity
        dy = Decimal("1E-9")
        p_sm = dirty_from_yield(v, Decimal("0.05") + dy, ts.freq)
        q_sm = quantity(d, Decimal("0.05") + dy, p_sm, p0)
        assert q_sm is not None
        arc_val = arc_elasticity(q0, q_sm, p0, p_sm)
        pt_val = point_elasticity(d, Decimal("0.05"), base.modified or Decimal("4"))
        assert arc_val is not None and pt_val is not None
        assert abs(arc_val - pt_val) <= Decimal("1E-6")

    def test_shock_below_minus_freq_raises_elasticity_error(self) -> None:
        cfg, ts, v, base = self._setup_bond()
        d = DemandCurveParams(
            isin=ts.isin,
            model=DemandModel.LOG_LINEAR,
            q0=Decimal("1000"),
            y0=Decimal("0.05"),
            beta=Decimal("10"),
            supply_qty=Decimal("1100"),
            shocks=(Decimal("-25000"),),  # -2.50 -> y = -2.45 <= -2
        )
        with pytest.raises(ElasticityError):
            analyze(d, v, base, ts.freq, cfg)
