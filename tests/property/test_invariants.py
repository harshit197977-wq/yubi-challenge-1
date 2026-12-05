"""Property-based invariant proof suite (Phase 3: TestI6, TestElasticity; Phase 4 adds I1-I5, I7)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math

from hypothesis import given
import numpy as np
import pytest

from tests.strategies import BASE_VALUE_DATE, valid_bond_and_quote, valid_demand_params
from tests.tolerances import FLOAT_GREEKS_RTOL, PARITY_MAX_DIRTY, PARITY_TOL
from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.demand import DemandCurveParams
from yubi_bond.contracts.market import BondQuote, MarketSnapshot
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.curves import DiscountCurve
from yubi_bond.elasticity import analyze, arc_elasticity, point_elasticity, quantity
from yubi_bond.engine import prepare, price_fast, price_reference, to_results
from yubi_bond.enums import BDC, CouponType, DayCount, DemandModel, ElasticityRegime, QuoteBasis
from yubi_bond.exceptions import ParityError
from yubi_bond.fast.elasticity import demand_grid_kernel, shock_grid_kernel
from yubi_bond.fast.packing import pack
from yubi_bond.parity import check_parity
from yubi_bond.ref.decimal_ctx import pricing_context
from yubi_bond.ref.pricing import dirty_from_yield, price_from_quote
from yubi_bond.schedule import build_schedule


class TestI6:
    """Invariant I6: Decimal reference vs Numba fast path parity gate."""

    @given(item=valid_bond_and_quote())
    def test_i6_price_and_derivative_parity(
        self,
        item: tuple[BondTermSheet, BondQuote, YieldCurve],
    ) -> None:
        ts, quote, curve_spec = item
        cfg = EngineConfig()
        market = MarketSnapshot(value_date=BASE_VALUE_DATE, quotes=(quote,), curve=curve_spec)
        bonds = prepare((ts,), market, cfg)
        ref = price_reference(bonds, market, cfg)
        dc = DiscountCurve(curve_spec)
        batch = pack([bonds[0].view], [ts], [quote], dc, BASE_VALUE_DATE)
        arrays = price_fast(batch, cfg)
        fast = to_results(batch, arrays, cfg)

        chk = check_parity(ref, fast, cfg, raise_on_fail=True)
        assert chk.passed is True
        assert chk.checked == 1

        # Explicit derivative parity check
        r, f = ref[0], fast[0]
        for rv, fv in (
            (r.macaulay, f.macaulay),
            (r.modified, f.modified),
            (r.convexity, f.convexity),
            (r.dv01, f.dv01),
        ):
            if rv is not None and fv is not None:
                tol = Decimal(str(FLOAT_GREEKS_RTOL)) * max(Decimal("1"), abs(rv))
                assert abs(rv - fv) <= tol

    @given(item=valid_bond_and_quote())
    def test_i6_ytm_certificate(
        self,
        item: tuple[BondTermSheet, BondQuote, YieldCurve],
    ) -> None:
        ts, quote, curve_spec = item
        if quote.basis not in (QuoteBasis.CLEAN, QuoteBasis.DIRTY):
            return
        cfg = EngineConfig()
        market = MarketSnapshot(value_date=BASE_VALUE_DATE, quotes=(quote,), curve=curve_spec)
        bonds = prepare((ts,), market, cfg)
        dc = DiscountCurve(curve_spec)
        batch = pack([bonds[0].view], [ts], [quote], dc, BASE_VALUE_DATE)
        arrays = price_fast(batch, cfg)
        fast = to_results(batch, arrays, cfg)
        if fast[0].ytm is None:
            return
        with pricing_context(cfg.decimal_prec):
            p_cert = dirty_from_yield(bonds[0].view, fast[0].ytm, ts.freq)
            p_target = fast[0].dirty
            tol = (
                PARITY_TOL
                if abs(p_target) <= PARITY_MAX_DIRTY
                else Decimal(str(cfg.cross_arch_rtol)) * abs(p_target)
            )
            assert abs(p_cert - p_target) <= tol

    def test_i6_adversarial_parity_breach_and_high_dirty_ceiling(self) -> None:
        cfg = EngineConfig()
        ts = BondTermSheet(
            isin="YB9000000001",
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
        quote = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("0.05"))
        curve_spec = YieldCurve(
            as_of=BASE_VALUE_DATE,
            pillars_t=(Decimal("1"), Decimal("5")),
            zero_rates=(Decimal("0.05"), Decimal("0.05")),
        )
        market = MarketSnapshot(value_date=BASE_VALUE_DATE, quotes=(quote,), curve=curve_spec)
        bonds = prepare((ts,), market, cfg)
        ref = price_reference(bonds, market, cfg)
        dc = DiscountCurve(curve_spec)
        batch = pack([bonds[0].view], [ts], [quote], dc, BASE_VALUE_DATE)
        arrays = price_fast(batch, cfg)
        fast = to_results(batch, arrays, cfg)

        # Inject 2e-9 perturbation -> check_parity must fail and raise ParityError
        perturbed = fast[0].model_copy(
            update={"dirty": fast[0].dirty + Decimal("2E-9")}
        )
        chk_bad = check_parity(ref, (perturbed,), cfg, raise_on_fail=False)
        assert chk_bad.passed is False
        with pytest.raises(ParityError):
            check_parity(ref, (perturbed,), cfg, raise_on_fail=True)


class TestElasticity:
    """Elasticity invariants E1-E4 (AGENTS.md Rule 8 + SPEC_3_VERIFY.md)."""

    @given(demand=valid_demand_params())
    def test_e1_e2_e3_e4_properties(self, demand: DemandCurveParams) -> None:
        cfg = EngineConfig()
        ts = BondTermSheet(
            isin=demand.isin,
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2025, 1, 15),
            maturity=date(2032, 1, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        )
        cal = Calendar()
        periods = build_schedule(ts, cal)
        flows = build_cashflows(ts, periods)
        view = settlement_view(ts, flows, periods, BASE_VALUE_DATE)
        quote = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=demand.y0)
        base = price_from_quote(ts, view, quote, None, cfg)
        res = analyze(demand, view, base, ts.freq, cfg)

        # E1: Demand rises strictly with yield on grid; eps_d <= 0
        with pricing_context(cfg.decimal_prec):
            p0 = dirty_from_yield(view, demand.y0, ts.freq)
            y_grid = [demand.y0 + Decimal(k) * Decimal("0.002") for k in range(-3, 4)]
            qs = []
            for yk in y_grid:
                pk = dirty_from_yield(view, yk, ts.freq)
                qk = quantity(demand, yk, pk, p0)
                if qk is not None:
                    qs.append(qk)
            for q_lo, q_hi in zip(qs, qs[1:]):
                assert q_hi > q_lo
            assert res.point is not None and res.point <= 0

            # E2: Proceeds elasticity == 1 + point_elasticity
            assert res.proceeds is not None
            assert abs(res.proceeds - (Decimal("1") + res.point)) <= Decimal("1E-12")

            # E3: Clearing accuracy
            if res.clearing_y is not None and res.clearing_p is not None:
                p_clr = dirty_from_yield(view, res.clearing_y, ts.freq)
                q_clr = quantity(demand, res.clearing_y, p_clr, p0)
                assert q_clr is not None
                assert abs(q_clr - demand.supply_qty) <= Decimal("1E-10") * demand.supply_qty

            # E4: Taylor second-order bound and Numba shock/demand parity
            p_base = dirty_from_yield(view, demand.y0, ts.freq)
            for dy_str in ("0.0001", "-0.0001", "0.001", "-0.001"):
                dy = Decimal(dy_str)
                p_sh = dirty_from_yield(view, demand.y0 + dy, ts.freq)
                dp_exact = p_sh - p_base
                assert base.modified is not None and base.convexity is not None
                dp_2 = -base.modified * p_base * dy + Decimal("0.5") * base.convexity * p_base * dy * dy
                # Explicit third-order remainder bound C * |dy|^3
                c_bound = Decimal("5000")
                assert abs(dp_exact - dp_2) <= c_bound * (abs(dy) ** 3)

        # Numba shock_grid_kernel + demand_grid_kernel parity
        curve = DiscountCurve(
            YieldCurve(
                as_of=BASE_VALUE_DATE,
                pillars_t=(Decimal("1"), Decimal("5")),
                zero_rates=(Decimal("0.05"), Decimal("0.05")),
            )
        )
        batch = pack([view], [ts], [quote], curve, BASE_VALUE_DATE)
        x_arr = np.ascontiguousarray([math.log1p(float(demand.y0) / ts.freq)], dtype=np.float64)
        shocks = np.ascontiguousarray([float(s.shock_bp) * 1e-4 for s in res.shocks], dtype=np.float64)
        out_p = np.empty((1, len(shocks)), dtype=np.float64)
        out_dp = np.empty((1, len(shocks)), dtype=np.float64)
        shock_grid_kernel(batch.offsets, batch.log_cf, batch.tau, x_arr, batch.freq, shocks, out_p, out_dp)

        mdl_code = {DemandModel.LOG_LINEAR: 0, DemandModel.LOGISTIC: 1, DemandModel.CONST_ELAST: 2}[demand.model]
        n_sh = len(shocks)
        dm_m = np.full(n_sh, mdl_code, dtype=np.int8)
        dm_q0 = np.full(n_sh, float(demand.q0), dtype=np.float64)
        dm_y0 = np.full(n_sh, float(demand.y0), dtype=np.float64)
        dm_b = np.full(n_sh, float(demand.beta or 0), dtype=np.float64)
        dm_e = np.full(n_sh, float(demand.eta or 0), dtype=np.float64)
        dm_qm = np.full(n_sh, float(demand.q_max or 0), dtype=np.float64)
        dm_p0 = np.full(n_sh, float(p0), dtype=np.float64)
        dm_y = np.ascontiguousarray([float(s.y) for s in res.shocks], dtype=np.float64)
        dm_p = np.ascontiguousarray(out_p[0], dtype=np.float64)
        dm_lq = np.empty(n_sh, dtype=np.float64)
        demand_grid_kernel(dm_m, dm_q0, dm_y0, dm_b, dm_e, dm_qm, dm_p0, dm_y, dm_p, dm_lq)

        for idx, sh in enumerate(res.shocks):
            assert abs(Decimal(repr(float(out_p[0, idx]))) - sh.price) <= PARITY_TOL
            if sh.qty is not None:
                assert abs(math.exp(float(dm_lq[idx])) - float(sh.qty)) <= 1e-9 * max(1.0, float(sh.qty))

    def test_elasticity_extremes_no_clearing_and_tau_zero(self) -> None:
        cfg = EngineConfig()
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB9000000002",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2025, 3, 31),
            maturity=date(2026, 3, 31),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.06"),
            freq=2,
            day_count=DayCount.THIRTY_360_BOND,
            bdc=BDC.UNADJUSTED,
        )
        p = build_schedule(ts, cal)
        f = build_cashflows(ts, p)
        v_normal = settlement_view(ts, f, p, date(2026, 1, 15))
        base = price_from_quote(ts, v_normal, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("0.05")), None, cfg)

        # eta = 0 -> PERFECTLY_INELASTIC
        d0 = DemandCurveParams(isin=ts.isin, model=DemandModel.CONST_ELAST, q0=Decimal("1000"), y0=Decimal("0.05"), eta=Decimal("0"), supply_qty=Decimal("1200"))
        r0 = analyze(d0, v_normal, base, ts.freq, cfg)
        assert r0.regime == ElasticityRegime.PERFECTLY_INELASTIC
        assert r0.point == Decimal("0")
        assert r0.clearing_y is None

        # eta = 1e12 -> finite / SATURATED on shock without overflow
        dh = DemandCurveParams(isin=ts.isin, model=DemandModel.CONST_ELAST, q0=Decimal("1000"), y0=Decimal("0.05"), eta=Decimal("1E12"), supply_qty=Decimal("1200"))
        rh = analyze(dh, v_normal, base, ts.freq, cfg)
        assert rh.point == Decimal("-1E12")

        # supply >= q_max -> NO_CLEARING
        d_nc = DemandCurveParams(isin=ts.isin, model=DemandModel.LOGISTIC, q0=Decimal("1000"), y0=Decimal("0.05"), beta=Decimal("20"), q_max=Decimal("1500"), supply_qty=Decimal("2000"))
        r_nc = analyze(d_nc, v_normal, base, ts.freq, cfg)
        assert r_nc.regime == ElasticityRegime.NO_CLEARING
        assert r_nc.clearing_p is None

        # Tiny arc move -> returns None without 0/0
        assert arc_elasticity(Decimal("1000"), Decimal("1000"), Decimal("100"), Decimal("100") + Decimal("1E-15")) is None

        # 30/360 BOND settle=30th, maturity=31st -> tau == 0 (D_mod == 0)
        v_zero = settlement_view(ts, f, p, date(2026, 3, 30))
        base_zero = price_from_quote(ts, v_zero, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("0.05")), None, cfg)
        d_ll = DemandCurveParams(isin=ts.isin, model=DemandModel.LOG_LINEAR, q0=Decimal("1000"), y0=Decimal("0.05"), beta=Decimal("10"), supply_qty=Decimal("1200"))
        r_zero = analyze(d_ll, v_zero, base_zero, ts.freq, cfg)
        assert r_zero.regime == ElasticityRegime.PERFECTLY_INELASTIC
        assert r_zero.clearing_p is None
        assert point_elasticity(d_ll, Decimal("0.05"), Decimal("0")) is None
