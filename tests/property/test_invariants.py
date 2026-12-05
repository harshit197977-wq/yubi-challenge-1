"""Hypothesis invariant proof suite (I1-I7, TestElasticity, TestRoundTrip, supplementary)."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from hypothesis import given
from hypothesis import strategies as st
import numpy as np
import pytest

from tests.oracle.fraction_oracle import (
    fraction_to_grid,
    oracle_dirty_price,
    oracle_year_fraction,
)
from tests.strategies import BASE_VALUE_DATE, valid_bond_and_quote, valid_demand_params
from tests.tolerances import (
    DECIMAL_ADDITIVITY_TOL,
    DECIMAL_ROUNDTRIP_PRICE_TOL,
    DECIMAL_YTM_FTOL,
    FD_CONVEXITY_RTOL,
    FLOAT_CLEAN_ACC_DIRTY_TOL,
    FLOAT_GREEKS_RTOL,
    FLOAT_PAR_TOL,
    FLOAT_ROUNDTRIP_PRICE_TOL,
    ORACLE_PRICE_TOL,
    PARITY_MAX_DIRTY,
    PARITY_TOL,
    PRICE_GRID,
    THIRTY_360_BOUND,
)
from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.demand import DemandCurveParams
from yubi_bond.contracts.market import BondQuote, MarketSnapshot
from yubi_bond.contracts.termsheet import AmortStep, BondTermSheet
from yubi_bond.curves import DiscountCurve
from yubi_bond.daycount import days_30_360, period_fraction, year_fraction
from yubi_bond.elasticity import analyze, arc_elasticity, point_elasticity, quantity
from yubi_bond.engine import prepare, price_fast, price_reference, to_results
from yubi_bond.enums import (
    BDC,
    CouponType,
    DayCount,
    DemandModel,
    ElasticityRegime,
    Interpolation,
    QuoteBasis,
    SolverStatus,
)
from yubi_bond.exceptions import ParityError, SolverError
from yubi_bond.fast.elasticity import demand_grid_kernel, shock_grid_kernel
from yubi_bond.fast.packing import pack
from yubi_bond.io import generate_sample, sha256_of
from yubi_bond.parity import check_parity
from yubi_bond.ref.decimal_ctx import pricing_context, to_grid
from yubi_bond.ref.pricing import dirty_from_yield, price_from_quote
from yubi_bond.ref.risk import delta_price_exact, risk_measures
from yubi_bond.schedule import add_months, build_schedule


class TestI1:
    """Invariant I1: Clean + Accrued == Dirty (exact in Decimal, <= 4e-14 in float64)."""

    @given(item=valid_bond_and_quote())
    def test_i1_decimal_exact_and_grid(
        self,
        item: tuple[BondTermSheet, BondQuote, YieldCurve],
    ) -> None:
        ts, quote, curve_spec = item
        cfg = EngineConfig()
        market = MarketSnapshot(value_date=BASE_VALUE_DATE, quotes=(quote,), curve=curve_spec)
        bonds = prepare((ts,), market, cfg)
        ref = price_reference(bonds, market, cfg)[0]

        with pricing_context(cfg.decimal_prec):
            assert ref.clean + ref.accrued == ref.dirty
            for field in (ref.clean, ref.accrued, ref.dirty):
                assert field == to_grid(field, PRICE_GRID)

    @given(item=valid_bond_and_quote())
    def test_i1_float_path(
        self,
        item: tuple[BondTermSheet, BondQuote, YieldCurve],
    ) -> None:
        ts, quote, curve_spec = item
        cfg = EngineConfig()
        market = MarketSnapshot(value_date=BASE_VALUE_DATE, quotes=(quote,), curve=curve_spec)
        bonds = prepare((ts,), market, cfg)
        dc = DiscountCurve(curve_spec)
        batch = pack([bonds[0].view], [ts], [quote], dc, BASE_VALUE_DATE)
        arr = price_fast(batch, cfg)
        c, a, d = float(arr.clean[0]), float(arr.accrued[0]), float(arr.dirty[0])
        assert abs((c + a) - d) <= FLOAT_CLEAN_ACC_DIRTY_TOL * max(1.0, abs(d) / 100.0)


class TestI2:
    """Invariant I2: Par identity scoped strictly per AGENTS.md Rule 7."""

    @given(
        freq=st.sampled_from([1, 2, 4, 12]),
        dc=st.sampled_from([DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US]),
        cpn_bps=st.integers(min_value=50, max_value=1200),
        n_years=st.integers(min_value=1, max_value=10),
    )
    def test_par_exact_icma_30360(
        self,
        freq: int,
        dc: DayCount,
        cpn_bps: int,
        n_years: int,
    ) -> None:
        cfg = EngineConfig()
        rate = Decimal(cpn_bps).scaleb(-4)
        settle = date(2026, 5, 15)
        ts = BondTermSheet(
            isin="YB0000000201",
            ccy="USD",
            face=Decimal("1000"),
            issue=add_months(settle, -(12 // freq), eom=False),
            maturity=add_months(settle, n_years * 12, eom=False),
            coupon_type=CouponType.FIXED,
            rate=rate,
            freq=freq,
            day_count=dc,
            bdc=BDC.UNADJUSTED,
        )
        cal = Calendar()
        periods = build_schedule(ts, cal)
        flows = build_cashflows(ts, periods)
        view = settlement_view(ts, flows, periods, settle)
        assert all(cf.pf == Decimal("1") for cf in view.flows)
        with pricing_context(cfg.decimal_prec):
            assert all(cf.alpha == Decimal("1") / Decimal(freq) for cf in view.flows)

        quote = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=rate)
        res = price_from_quote(ts, view, quote, None, cfg)
        assert res.clean == Decimal("100.0000000000000000")
        assert res.accrued == Decimal("0.0000000000000000")

        curve = DiscountCurve(
            YieldCurve(
                as_of=settle,
                pillars_t=(Decimal("1"), Decimal("5")),
                zero_rates=(Decimal("0.04"), Decimal("0.04")),
            )
        )
        batch = pack([view], [ts], [quote], curve, settle)
        arr = price_fast(batch, cfg)
        assert abs(float(arr.clean[0]) - 100.0) <= FLOAT_PAR_TOL

    @given(
        freq=st.sampled_from([1, 2, 4]),
        dc=st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F]),
        cpn_bps=st.integers(min_value=100, max_value=1000),
    )
    def test_par_other_conventions_vs_oracle(
        self,
        freq: int,
        dc: DayCount,
        cpn_bps: int,
    ) -> None:
        from fractions import Fraction

        cfg = EngineConfig()
        rate = Decimal(cpn_bps).scaleb(-4)
        settle = date(2026, 5, 15)
        ts = BondTermSheet(
            isin="YB0000000202",
            ccy="USD",
            face=Decimal("100"),
            issue=add_months(settle, -(12 // freq), eom=False),
            maturity=add_months(settle, 24, eom=False),
            coupon_type=CouponType.FIXED,
            rate=rate,
            freq=freq,
            day_count=dc,
            bdc=BDC.UNADJUSTED,
        )
        cal = Calendar()
        periods = build_schedule(ts, cal)
        flows = build_cashflows(ts, periods)
        view = settlement_view(ts, flows, periods, settle)
        quote = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=rate)
        res = price_from_quote(ts, view, quote, None, cfg)

        rate_f = Fraction(cpn_bps, 10000)
        oracle_cfs = [
            Fraction(100)
            * rate_f
            * oracle_year_fraction(p.accrual_start, p.accrual_end, dc.value, freq=freq, quasi=p.quasi)
            + (Fraction(100) if i == len(periods) - 2 else Fraction(0))
            for i, p in enumerate(periods[1:])
        ]
        oracle_taus = [Fraction(i + 1, 1) for i in range(len(periods) - 1)]
        oracle_dirty = oracle_dirty_price(oracle_cfs, oracle_taus, rate_f, freq)
        assert abs(res.clean - fraction_to_grid(oracle_dirty, 16)) <= ORACLE_PRICE_TOL


class TestI3:
    """Invariant I3: Strict monotonicity dP/dy < 0 for tau > 0."""

    @given(item=valid_bond_and_quote())
    def test_i3_strict_decimal_and_numba(
        self,
        item: tuple[BondTermSheet, BondQuote, YieldCurve],
    ) -> None:
        ts, quote, curve_spec = item
        cfg = EngineConfig()
        market = MarketSnapshot(value_date=BASE_VALUE_DATE, quotes=(quote,), curve=curve_spec)
        bonds = prepare((ts,), market, cfg)
        view = bonds[0].view
        if not view.flows or all(t == 0 for t in view.tau):
            return

        # 25-point yield grid in [-5%, 60%]
        y_grid = [Decimal("-0.05") + Decimal(k) * Decimal("0.027") for k in range(25)]
        with pricing_context(cfg.decimal_prec):
            prices_dec = [dirty_from_yield(view, yk, ts.freq) for yk in y_grid]
            for p_lo, p_hi in zip(prices_dec, prices_dec[1:]):
                assert p_lo > p_hi

        # Numba grid monotonicity & analytic signs
        dc = DiscountCurve(curve_spec)
        prices_nb: list[float] = []
        for yk in y_grid:
            qk = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=yk)
            batch = pack([view], [ts], [qk], dc, BASE_VALUE_DATE)
            arr = price_fast(batch, cfg)
            prices_nb.append(float(arr.dirty[0]))
            if yk == Decimal("0.058"):
                assert float(arr.mod_duration[0]) > 0.0
                assert float(arr.dv01[0]) > 0.0

        for p_lo, p_hi in zip(prices_nb, prices_nb[1:]):
            if p_hi > 1e-6:
                assert p_lo > p_hi
            else:
                assert math.log(p_lo) > math.log(p_hi)

        # Analytic Decimal sign
        rm = risk_measures(view, Decimal("0.05"), ts.freq)
        assert rm.modified > 0
        assert rm.dv01 > 0


class TestI4:
    """Invariant I4: Strict convexity d2P/dy2 > 0 for tau > 0."""

    @given(
        item=valid_bond_and_quote(),
        y_bps=st.integers(min_value=-200, max_value=2000),
    )
    def test_i4_second_difference_and_analytic_convexity(
        self,
        item: tuple[BondTermSheet, BondQuote, YieldCurve],
        y_bps: int,
    ) -> None:
        ts, quote, curve_spec = item
        cfg = EngineConfig()
        market = MarketSnapshot(value_date=BASE_VALUE_DATE, quotes=(quote,), curve=curve_spec)
        bonds = prepare((ts,), market, cfg)
        view = bonds[0].view
        if not view.flows or all(t == 0 for t in view.tau):
            return

        y = Decimal(y_bps).scaleb(-4)
        h = Decimal("1E-4")
        with pricing_context(cfg.decimal_prec):
            p0 = dirty_from_yield(view, y, ts.freq)
            d2 = delta_price_exact(view, y, h, ts.freq) + delta_price_exact(view, y, -h, ts.freq)
            assert d2 > 0

            rm = risk_measures(view, y, ts.freq)
            assert rm.convexity > 0
            fd_conv = d2 / (h * h * p0)
            assert abs(rm.convexity - fd_conv) / abs(rm.convexity) <= FD_CONVEXITY_RTOL


class TestI5:
    """Invariant I5: Day-count additivity, 30/360 bounds, and full period fraction == 1."""

    @given(
        dc=st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA]),
        d1_off=st.integers(min_value=0, max_value=400),
        d2_delta=st.integers(min_value=0, max_value=400),
        d3_delta=st.integers(min_value=0, max_value=400),
    )
    def test_i5_act_additivity_property(
        self,
        dc: DayCount,
        d1_off: int,
        d2_delta: int,
        d3_delta: int,
    ) -> None:
        base = date(2023, 1, 1)
        a = base + timedelta(days=d1_off)
        b = a + timedelta(days=d2_delta)
        c = b + timedelta(days=d3_delta)
        with pricing_context(50):
            ab = year_fraction(a, b, dc, freq=2, quasi=(), eom=False, maturity=c)
            bc = year_fraction(b, c, dc, freq=2, quasi=(), eom=False, maturity=c)
            ac = year_fraction(a, c, dc, freq=2, quasi=(), eom=False, maturity=c)
            assert abs((ab + bc) - ac) <= DECIMAL_ADDITIVITY_TOL

    @given(
        dc=st.sampled_from([DayCount.THIRTY_360_US, DayCount.THIRTY_360_BOND, DayCount.THIRTY_E_360]),
        d1_off=st.integers(min_value=0, max_value=800),
        span=st.integers(min_value=0, max_value=120),
    )
    def test_i5_30360_bounds_property(
        self,
        dc: DayCount,
        d1_off: int,
        span: int,
    ) -> None:
        a = date(2023, 1, 1) + timedelta(days=d1_off)
        b = a + timedelta(days=span)
        with pricing_context(50):
            yf = year_fraction(a, b, dc, freq=2, quasi=(), eom=True, maturity=date(2030, 12, 31))
            assert yf >= Decimal("0")
            act = Decimal(span) / Decimal(360)
            assert abs(yf - act) <= THIRTY_360_BOUND + DECIMAL_ADDITIVITY_TOL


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

        perturbed = fast[0].model_copy(
            update={"dirty": fast[0].dirty + Decimal("2E-9")}
        )
        chk_bad = check_parity(ref, (perturbed,), cfg, raise_on_fail=False)
        assert chk_bad.passed is False
        with pytest.raises(ParityError):
            check_parity(ref, (perturbed,), cfg, raise_on_fail=True)


class TestI7:
    """Invariant I7: Deterministic bit-exact Decimal outputs and cross-arch float tolerance."""

    def test_i7_bitexact_across_pythonhashseed_subprocesses(self) -> None:
        code = (
            "from yubi_bond.config import EngineConfig; "
            "from yubi_bond.engine import prepare, price_reference; "
            "from yubi_bond.io import generate_sample, sha256_of; "
            "cfg = EngineConfig(n_sample_bonds=16); "
            "terms, mkt = generate_sample(cfg); "
            "bonds = prepare(terms, mkt, cfg); "
            "ref = price_reference(bonds, mkt, cfg); "
            "print(sha256_of([r.model_dump(mode='python') for r in ref]))"
        )
        hashes: list[str] = []
        for seed_env in ("0", "1", "2"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed_env
            env["PYTHONPATH"] = "src"
            out = subprocess.check_output(
                [sys.executable, "-c", code],
                env=env,
                text=True,
            ).strip()
            hashes.append(out)
        assert len(set(hashes)) == 1
        assert len(hashes[0]) == 64

    def test_i7_golden_decimal_hash_and_float_vectors(self) -> None:
        cfg = EngineConfig(n_sample_bonds=16)
        terms, market = generate_sample(cfg)
        bonds = prepare(terms, market, cfg)
        ref = price_reference(bonds, market, cfg)
        dc = DiscountCurve(market.curve)
        batch = pack(
            [b.view for b in bonds],
            [b.terms for b in bonds],
            [b.quote for b in bonds],
            dc,
            market.value_date,
        )
        fast_arr = price_fast(batch, cfg)

        dec_sha = sha256_of([r.model_dump(mode="python") for r in ref])
        sha_path = Path("tests/golden/decimal_sha256.txt")
        vec_path = Path("tests/golden/float_vectors.json")
        assert sha_path.exists() and vec_path.exists()
        assert dec_sha == sha_path.read_text(encoding="utf-8").strip()

        expected_floats = json.loads(vec_path.read_text(encoding="utf-8"))
        for idx, rec in enumerate(expected_floats):
            got_dirty = float(fast_arr.dirty[idx])
            exp_dirty = float(rec["dirty"])
            assert abs(got_dirty - exp_dirty) <= cfg.cross_arch_rtol * max(1.0, abs(exp_dirty))

    def test_i7_short_dated_price_residual(self) -> None:
        """Attack 4: for short-dated bonds (tau < 7 days), judge solver accuracy in price space."""
        cfg = EngineConfig()
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB9000000007",
            ccy="USD",
            face=Decimal("100"),
            issue=date(2025, 6, 15),
            maturity=date(2026, 6, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.06"),
            freq=2,
            day_count=DayCount.ACT_365F,
            bdc=BDC.UNADJUSTED,
        )
        periods = build_schedule(ts, cal)
        flows = build_cashflows(ts, periods)
        settle = date(2026, 6, 11)  # 4 days to maturity
        view = settlement_view(ts, flows, periods, settle)
        quote = BondQuote(isin=ts.isin, basis=QuoteBasis.CLEAN, value=Decimal("100.01"))
        curve = DiscountCurve(
            YieldCurve(
                as_of=settle,
                pillars_t=(Decimal("1"),),
                zero_rates=(Decimal("0.04"),),
            )
        )
        batch = pack([view], [ts], [quote], curve, settle)
        arr = price_fast(batch, cfg)
        fast = to_results(batch, arr, cfg)[0]
        assert fast.ytm is not None
        with pricing_context(cfg.decimal_prec):
            p_dec = dirty_from_yield(view, fast.ytm, ts.freq)
            assert abs(p_dec - fast.dirty) <= Decimal("1E-12")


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

            assert res.proceeds is not None
            assert abs(res.proceeds - (Decimal("1") + res.point)) <= Decimal("1E-12")

            if res.clearing_y is not None and res.clearing_p is not None:
                p_clr = dirty_from_yield(view, res.clearing_y, ts.freq)
                q_clr = quantity(demand, res.clearing_y, p_clr, p0)
                assert q_clr is not None
                assert abs(q_clr - demand.supply_qty) <= Decimal("1E-10") * demand.supply_qty

            p_base = dirty_from_yield(view, demand.y0, ts.freq)
            for dy_str in ("0.0001", "-0.0001", "0.001", "-0.001"):
                dy = Decimal(dy_str)
                p_sh = dirty_from_yield(view, demand.y0 + dy, ts.freq)
                dp_exact = p_sh - p_base
                assert base.modified is not None and base.convexity is not None
                dp_2 = -base.modified * p_base * dy + Decimal("0.5") * base.convexity * p_base * dy * dy
                c_bound = Decimal("5000")
                assert abs(dp_exact - dp_2) <= c_bound * (abs(dy) ** 3)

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

        d0 = DemandCurveParams(isin=ts.isin, model=DemandModel.CONST_ELAST, q0=Decimal("1000"), y0=Decimal("0.05"), eta=Decimal("0"), supply_qty=Decimal("1200"))
        r0 = analyze(d0, v_normal, base, ts.freq, cfg)
        assert r0.regime == ElasticityRegime.PERFECTLY_INELASTIC
        assert r0.point == Decimal("0")
        assert r0.clearing_y is None

        dh = DemandCurveParams(isin=ts.isin, model=DemandModel.CONST_ELAST, q0=Decimal("1000"), y0=Decimal("0.05"), eta=Decimal("1E12"), supply_qty=Decimal("1200"))
        rh = analyze(dh, v_normal, base, ts.freq, cfg)
        assert rh.point == Decimal("-1E12")

        d_nc = DemandCurveParams(isin=ts.isin, model=DemandModel.LOGISTIC, q0=Decimal("1000"), y0=Decimal("0.05"), beta=Decimal("20"), q_max=Decimal("1500"), supply_qty=Decimal("2000"))
        r_nc = analyze(d_nc, v_normal, base, ts.freq, cfg)
        assert r_nc.regime == ElasticityRegime.NO_CLEARING
        assert r_nc.clearing_p is None

        assert arc_elasticity(Decimal("1000"), Decimal("1000"), Decimal("100"), Decimal("100") + Decimal("1E-15")) is None

        v_zero = settlement_view(ts, f, p, date(2026, 3, 30))
        base_zero = price_from_quote(ts, v_zero, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=Decimal("0.05")), None, cfg)
        d_ll = DemandCurveParams(isin=ts.isin, model=DemandModel.LOG_LINEAR, q0=Decimal("1000"), y0=Decimal("0.05"), beta=Decimal("10"), supply_qty=Decimal("1200"))
        r_zero = analyze(d_ll, v_zero, base_zero, ts.freq, cfg)
        assert r_zero.regime == ElasticityRegime.PERFECTLY_INELASTIC
        assert r_zero.clearing_p is None
        assert point_elasticity(d_ll, Decimal("0.05"), Decimal("0")) is None


class TestRoundTrip:
    """YTM -> Price -> YTM and Price -> YTM -> Price round-trip tests (Decimal & Numba)."""

    @given(
        item=valid_bond_and_quote(),
        y_bps=st.integers(min_value=-200, max_value=3000),
    )
    def test_yield_price_yield_roundtrip(
        self,
        item: tuple[BondTermSheet, BondQuote, YieldCurve],
        y_bps: int,
    ) -> None:
        ts, _, curve_spec = item
        cfg = EngineConfig()
        y0 = Decimal(y_bps).scaleb(-4)
        eff_f = ts.freq if ts.freq > 0 else 1
        if y0 <= -Decimal(eff_f):
            return
        cal = Calendar()
        periods = build_schedule(ts, cal)
        flows = build_cashflows(ts, periods)
        view = settlement_view(ts, flows, periods, BASE_VALUE_DATE)
        if not view.flows or all(t == 0 for t in view.tau):
            return

        # 1. Decimal: y0 -> dirty -> y1 -> P(y1)
        q_y = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y0)
        res_y = price_from_quote(ts, view, q_y, None, cfg)
        q_d = BondQuote(isin=ts.isin, basis=QuoteBasis.DIRTY, value=res_y.dirty)
        res_d = price_from_quote(ts, view, q_d, None, cfg)
        assert res_d.ytm is not None
        assert res_d.solver.residual <= DECIMAL_YTM_FTOL
        assert res_d.solver.iterations <= cfg.newton_max_iter + cfg.brent_max_iter
        with pricing_context(cfg.decimal_prec):
            p_re = dirty_from_yield(view, res_d.ytm, ts.freq)
            assert abs(p_re - res_y.dirty) <= DECIMAL_ROUNDTRIP_PRICE_TOL

        # 2. Numba: dirty -> y_nb -> P_dec(y_nb)
        dc = DiscountCurve(curve_spec)
        batch = pack([view], [ts], [q_d], dc, BASE_VALUE_DATE)
        arr = price_fast(batch, cfg)
        fast = to_results(batch, arr, cfg)[0]
        assert fast.ytm is not None
        assert fast.solver.status in (SolverStatus.CONVERGED_NEWTON, SolverStatus.CONVERGED_BRENT)
        assert fast.solver.iterations <= cfg.newton_max_iter + cfg.brent_max_iter
        with pricing_context(cfg.decimal_prec):
            p_nb_re = dirty_from_yield(view, fast.ytm, ts.freq)
            tol = (
                Decimal(str(FLOAT_ROUNDTRIP_PRICE_TOL))
                if abs(res_y.dirty) <= PARITY_MAX_DIRTY
                else Decimal(str(cfg.cross_arch_rtol)) * abs(res_y.dirty)
            )
            assert abs(p_nb_re - res_y.dirty) <= tol

    def test_unreachable_target_raises_solver_error(self) -> None:
        cfg = EngineConfig()
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB9000000008",
            ccy="USD",
            face=Decimal("100"),
            issue=date(2025, 1, 15),
            maturity=date(2028, 1, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        )
        p = build_schedule(ts, cal)
        f = build_cashflows(ts, p)
        v = settlement_view(ts, f, p, date(2026, 1, 15))
        with pytest.raises(SolverError):
            price_from_quote(ts, v, BondQuote(isin=ts.isin, basis=QuoteBasis.DIRTY, value=Decimal("0")), None, cfg)
        with pytest.raises(SolverError):
            price_from_quote(
                ts,
                v,
                BondQuote(isin=ts.isin, basis=QuoteBasis.DIRTY, value=Decimal("1E11")),
                None,
                EngineConfig(x_abs_max=2.0),
            )


class TestSupplementaryProperties:
    """Additional algebraic identities: amort sum == face, D_mod*(1+y/f) == D_mac, curve DF > 0."""

    def test_amortization_sum_and_duration_and_curve_df(self) -> None:
        cal = Calendar()
        ts = BondTermSheet(
            isin="YB9000000009",
            ccy="USD",
            face=Decimal("1250"),
            issue=date(2025, 1, 15),
            maturity=date(2029, 1, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.06"),
            freq=1,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
            amort=(
                AmortStep(date=date(2026, 1, 15), pct_of_face=Decimal("20")),
                AmortStep(date=date(2027, 1, 15), pct_of_face=Decimal("30")),
                AmortStep(date=date(2028, 1, 15), pct_of_face=Decimal("25")),
            ),
        )
        p = build_schedule(ts, cal)
        f = build_cashflows(ts, p)
        assert sum(cf.principal for cf in f) == ts.face

        v = settlement_view(ts, f, p, date(2026, 7, 15))
        y = Decimal("0.05")
        rm = risk_measures(v, y, ts.freq)
        with pricing_context(50):
            assert abs(rm.modified * (Decimal("1") + y / Decimal(ts.freq)) - rm.macaulay) <= Decimal("1E-48")

        for interp in (Interpolation.LOG_LINEAR_DF, Interpolation.LINEAR_ZERO):
            yc = YieldCurve(
                as_of=date(2026, 12, 5),
                pillars_t=(Decimal("0.5"), Decimal("2"), Decimal("10")),
                zero_rates=(Decimal("0.18"), Decimal("-0.02"), Decimal("0.03")),
                interpolation=interp,
            )
            dc = DiscountCurve(yc)
            for t_str in ("0", "0.25", "1", "5", "50"):
                assert dc.df(Decimal(t_str)) > 0
