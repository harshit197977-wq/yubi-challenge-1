"""Golden reference vector tests and independent Fraction oracle checks."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import pytest

from tests.oracle.fraction_oracle import (
    fraction_to_grid,
    oracle_annuity_price,
    oracle_dirty_price,
    oracle_level_annuity_bond_price,
    oracle_period_fraction,
    oracle_pow,
    oracle_year_fraction,
)
from tests.tolerances import DECIMAL_YTM_FTOL, ORACLE_PRICE_TOL, PRICE_GRID
from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.market import BondQuote
from yubi_bond.contracts.termsheet import AmortStep, BondTermSheet, Lag, RateStep
from yubi_bond.curves import DiscountCurve
from yubi_bond.enums import BDC, CouponType, DayCount, Interpolation, QuoteBasis, SolverStatus, StubType
from yubi_bond.ref.decimal_ctx import pricing_context, to_grid
from yubi_bond.ref.pricing import dirty_from_yield, price_from_quote
from yubi_bond.ref.risk import delta_price_exact, risk_measures
from yubi_bond.schedule import add_months, build_schedule


def _make_ts(
    *,
    isin: str = "US0000000001",
    face: Decimal = Decimal("1000"),
    issue: date = date(2025, 5, 15),
    maturity: date = date(2028, 5, 15),
    first_coupon: date | None = None,
    coupon_type: CouponType = CouponType.FIXED,
    rate: Decimal = Decimal("0.05"),
    steps: tuple[RateStep, ...] = (),
    freq: int = 2,
    day_count: DayCount = DayCount.ACT_ACT_ICMA,
    bdc: BDC = BDC.UNADJUSTED,
    eom: bool = False,
    amort: tuple[AmortStep, ...] = (),
    stub: StubType = StubType.NONE,
    lag: Lag = Lag(),
    redemption: Decimal = Decimal("100"),
) -> BondTermSheet:
    return BondTermSheet(
        isin=isin,
        ccy="USD",
        face=face,
        issue=issue,
        first_coupon=first_coupon,
        maturity=maturity,
        coupon_type=coupon_type,
        rate=rate,
        steps=steps,
        freq=freq,
        day_count=day_count,
        bdc=bdc,
        eom=eom,
        amort=amort,
        stub=stub,
        lag=lag,
        redemption=redemption,
    )


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize(
    "dc",
    [
        DayCount.ACT_ACT_ICMA,
        DayCount.THIRTY_360_US,
        DayCount.THIRTY_360_BOND,
        DayCount.THIRTY_E_360,
    ],
)
def test_par_oracle_exact(freq: int, dc: DayCount) -> None:
    """I2 exact par identity on non-Feb-quirk coupon dates for periodic conventions."""
    cfg = EngineConfig()
    rate = Decimal("0.06")
    ts = _make_ts(
        issue=date(2025, 5, 15),
        maturity=date(2027, 5, 15),
        freq=freq,
        day_count=dc,
        rate=rate,
    )
    cal = Calendar()
    periods = build_schedule(ts, cal)
    flows = build_cashflows(ts, periods)
    settle = periods[1].accrual_start
    view = settlement_view(ts, flows, periods, settle)
    quote = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=rate)
    res = price_from_quote(ts, view, quote, None, cfg)

    assert res.clean == Decimal("100.0000000000000000")
    assert res.accrued == Decimal("0.0000000000000000")
    assert res.dirty == Decimal("100.0000000000000000")
    assert res.clean + res.accrued == res.dirty


@pytest.mark.parametrize("freq", [1, 2, 4])
@pytest.mark.parametrize("dc", [DayCount.ACT_360, DayCount.ACT_365F])
def test_par_oracle_dcf_conventions(freq: int, dc: DayCount) -> None:
    """ACT/360 and ACT/365F deviate from 100 at y == c and match the Fraction oracle."""
    cfg = EngineConfig()
    rate = Decimal("0.06")
    ts = _make_ts(
        issue=date(2025, 5, 15),
        maturity=date(2027, 5, 15),
        freq=freq,
        day_count=dc,
        rate=rate,
    )
    cal = Calendar()
    periods = build_schedule(ts, cal)
    flows = build_cashflows(ts, periods)
    settle = periods[1].accrual_start
    view = settlement_view(ts, flows, periods, settle)
    quote = BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=rate)
    res = price_from_quote(ts, view, quote, None, cfg)

    oracle_cfs = [
        Fraction(100) * Fraction(6, 100) * oracle_year_fraction(p.accrual_start, p.accrual_end, dc.value, freq=freq, quasi=p.quasi)
        + (Fraction(100) if i == len(periods) - 2 else Fraction(0))
        for i, p in enumerate(periods[1:])
    ]
    oracle_taus = [Fraction(i + 1, 1) for i in range(len(periods) - 1)]
    oracle_dirty = oracle_dirty_price(oracle_cfs, oracle_taus, Fraction(6, 100), freq)
    oracle_clean_grid = fraction_to_grid(oracle_dirty, 16)
    assert abs(res.clean - oracle_clean_grid) <= ORACLE_PRICE_TOL


@pytest.mark.parametrize("freq,n_periods", [(0, 5), (1, 5), (2, 10), (4, 12)])
def test_zero_coupon_oracle(freq: int, n_periods: int) -> None:
    """Zero-coupon bond matches exact rational 100 * (1 + y/f)^(-n) to 1e-16."""
    cfg = EngineConfig()
    eff_freq = freq if freq > 0 else 1
    issue = date(2025, 1, 15)
    maturity = add_months(issue, n_periods * (12 // eff_freq), eom=False)
    ts = _make_ts(
        issue=issue,
        maturity=maturity,
        coupon_type=CouponType.ZERO,
        rate=Decimal("0"),
        freq=freq,
        day_count=DayCount.ACT_ACT_ICMA,
    )
    cal = Calendar()
    periods = build_schedule(ts, cal)
    flows = build_cashflows(ts, periods)
    view = settlement_view(ts, flows, periods, issue)
    y = Decimal("0.045")
    res = price_from_quote(ts, view, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y), None, cfg)

    expected = fraction_to_grid(
        Fraction(100) * oracle_pow(Fraction(1) + Fraction(45, 1000) / eff_freq, Fraction(-n_periods)),
        16,
    )
    assert abs(res.dirty - expected) <= ORACLE_PRICE_TOL
    assert res.accrued == Decimal("0.0000000000000000")
    assert res.clean == res.dirty


def test_annuity_and_level_payment_oracle() -> None:
    """Fixed bond and level-payment amortizer match closed-form Fraction annuity formulas."""
    cfg = EngineConfig()
    # 1. Regular fixed bond on coupon date
    ts = _make_ts(
        issue=date(2025, 1, 15),
        maturity=date(2030, 1, 15),
        freq=2,
        rate=Decimal("0.05"),
        day_count=DayCount.ACT_ACT_ICMA,
    )
    cal = Calendar()
    periods = build_schedule(ts, cal)
    flows = build_cashflows(ts, periods)
    view = settlement_view(ts, flows, periods, periods[0].accrual_start)
    y = Decimal("0.0725")
    res = price_from_quote(ts, view, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y), None, cfg)
    expected = fraction_to_grid(
        oracle_annuity_price(Fraction(5, 100), Fraction(725, 10000), 2, 10),
        16,
    )
    assert abs(res.dirty - expected) <= ORACLE_PRICE_TOL

    # 2. Level-payment amortizing bond (5 equal annual payments at coupon=5%, yield=4%)
    # Equal-payment schedule constructed in Fraction so every total payment is constant
    r = Fraction(5, 100)
    n = 5
    pmt_pct = Fraction(100) * r / (Fraction(1) - (Fraction(1) + r) ** (-n))
    rem = Fraction(100)
    amort_steps: list[AmortStep] = []
    issue = date(2025, 1, 15)
    with pricing_context(50):
        for k in range(1, n + 1):
            dt = date(2025 + k, 1, 15)
            interest = rem * r
            prin = pmt_pct - interest
            rem -= prin
            if k == n:
                prin += rem
            pct_dec = Decimal(prin.numerator) / Decimal(prin.denominator)
            amort_steps.append(AmortStep(date=dt, pct_of_face=pct_dec.quantize(Decimal("1E-30"))))
        # Adjust last step so sum == 100 exactly
        sum_prev = sum(a.pct_of_face for a in amort_steps[:-1])
        amort_steps[-1] = AmortStep(date=amort_steps[-1].date, pct_of_face=Decimal("100") - sum_prev)

    ts_amort = _make_ts(
        isin="US0000000002",
        issue=issue,
        maturity=date(2030, 1, 15),
        freq=1,
        rate=Decimal("0.05"),
        day_count=DayCount.ACT_ACT_ICMA,
        amort=tuple(amort_steps),
    )
    p_a = build_schedule(ts_amort, cal)
    f_a = build_cashflows(ts_amort, p_a)
    v_a = settlement_view(ts_amort, f_a, p_a, issue)
    res_a = price_from_quote(ts_amort, v_a, BondQuote(isin=ts_amort.isin, basis=QuoteBasis.YIELD, value=Decimal("0.04")), None, cfg)
    expected_a = fraction_to_grid(oracle_level_annuity_bond_price(pmt_pct, Fraction(4, 100), 1, n), 16)
    assert abs(res_a.dirty - expected_a) <= ORACLE_PRICE_TOL


@pytest.mark.parametrize("freq,years,n_periods", [(1, 100, 100), (2, 100, 200)])
def test_near_perpetuity_oracle(freq: int, years: int, n_periods: int) -> None:
    """100Y fixed bonds match exact annuity formula and explicit perpetuity limit bound."""
    cfg = EngineConfig()
    issue = date(2025, 1, 15)
    maturity = date(2025 + years, 1, 15)
    ts = _make_ts(
        issue=issue,
        maturity=maturity,
        freq=freq,
        rate=Decimal("0.06"),
        day_count=DayCount.ACT_ACT_ICMA,
    )
    cal = Calendar()
    periods = build_schedule(ts, cal)
    flows = build_cashflows(ts, periods)
    view = settlement_view(ts, flows, periods, issue)
    y = Decimal("0.05")
    res = price_from_quote(ts, view, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y), None, cfg)

    oracle_p = oracle_annuity_price(Fraction(6, 100), Fraction(5, 100), freq, n_periods)
    assert abs(res.dirty - fraction_to_grid(oracle_p, 16)) <= ORACLE_PRICE_TOL

    v = Fraction(1) / (Fraction(1) + Fraction(5, 100) / freq)
    perp = Fraction(100) * Fraction(6, 100) / Fraction(5, 100)
    limit_bound = fraction_to_grid(Fraction(100) * abs(Fraction(1) - Fraction(6, 100) / Fraction(5, 100)) * (v**n_periods), 16)
    assert abs(res.dirty - fraction_to_grid(perp, 16)) <= limit_bound + Decimal("1E-12")


def test_1000_period_stress_oracle() -> None:
    """1000-period monthly bond matches exact rational annuity formula to 1e-16."""
    cfg = EngineConfig()
    issue = date(2025, 1, 15)
    maturity = add_months(issue, 1000, eom=False)
    ts = _make_ts(
        issue=issue,
        maturity=maturity,
        freq=12,
        rate=Decimal("0.06"),
        day_count=DayCount.ACT_ACT_ICMA,
    )
    cal = Calendar()
    periods = build_schedule(ts, cal)
    assert len(periods) == 1000
    flows = build_cashflows(ts, periods)
    view = settlement_view(ts, flows, periods, issue)
    y = Decimal("0.05")
    res = price_from_quote(ts, view, BondQuote(isin=ts.isin, basis=QuoteBasis.YIELD, value=y), None, cfg)
    oracle_p = oracle_annuity_price(Fraction(6, 100), Fraction(5, 100), 12, 1000)
    assert abs(res.dirty - fraction_to_grid(oracle_p, 16)) <= ORACLE_PRICE_TOL


def test_icma_leap_and_stub_vectors() -> None:
    """ACT/ACT ICMA leap-year accrual, EOM rolling, and short/long stubs match Fraction oracle."""
    cfg = EngineConfig()
    cal = Calendar()

    # 1. 15-Feb-2024 -> 15-Aug-2024 with settle 29-Feb-2024 (182-day period, 14 elapsed)
    ts_leap = _make_ts(
        issue=date(2024, 2, 15),
        maturity=date(2025, 8, 15),
        freq=2,
        rate=Decimal("0.06"),
        day_count=DayCount.ACT_ACT_ICMA,
    )
    p_leap = build_schedule(ts_leap, cal)
    f_leap = build_cashflows(ts_leap, p_leap)
    v_leap = settlement_view(ts_leap, f_leap, p_leap, date(2024, 2, 29))
    expected_acc = fraction_to_grid(Fraction(100) * Fraction(6, 100) * Fraction(14, 2 * 182), 16)
    with pricing_context(50):
        assert to_grid(v_leap.accrued, PRICE_GRID) == expected_acc
        assert v_leap.tau[0] == Decimal(168) / Decimal(182)

    # 2. 31-Aug-2023 -> 29-Feb-2024 EOM
    ts_eom = _make_ts(
        issue=date(2023, 8, 31),
        maturity=date(2025, 8, 31),
        freq=2,
        rate=Decimal("0.04"),
        day_count=DayCount.ACT_ACT_ICMA,
        eom=True,
    )
    p_eom = build_schedule(ts_eom, cal)
    assert p_eom[0].accrual_end == date(2024, 2, 29)
    assert p_eom[1].accrual_end == date(2024, 8, 31)
    assert p_eom[0].quasi == ((date(2023, 8, 31), date(2024, 2, 29)),)

    # 3. Short first stub: 15-Jan-2024 -> 15-Aug-2024 (quasi 15-Aug-2023 -> 15-Feb-2024 = 184d, elapsed 31d)
    ts_sf = _make_ts(
        issue=date(2024, 1, 15),
        maturity=date(2025, 8, 15),
        freq=2,
        rate=Decimal("0.06"),
        day_count=DayCount.ACT_ACT_ICMA,
        stub=StubType.SHORT_FIRST,
    )
    p_sf = build_schedule(ts_sf, cal)
    f_sf = build_cashflows(ts_sf, p_sf)
    assert p_sf[0].is_stub is True
    with pricing_context(50):
        assert f_sf[0].pf == Decimal(31) / Decimal(184)

    # 4. Long first stub: 15-Nov-2023 -> 15-Aug-2025 (LONG_FIRST => first coupon 15-Aug-2024)
    ts_lf = _make_ts(
        issue=date(2023, 11, 15),
        maturity=date(2025, 8, 15),
        freq=2,
        rate=Decimal("0.06"),
        day_count=DayCount.ACT_ACT_ICMA,
        stub=StubType.LONG_FIRST,
    )
    p_lf = build_schedule(ts_lf, cal)
    f_lf = build_cashflows(ts_lf, p_lf)
    assert p_lf[0].accrual_end == date(2024, 8, 15)
    expected_pf_lf = oracle_period_fraction(
        date(2023, 11, 15),
        date(2024, 8, 15),
        "ACT/ACT ICMA",
        freq=2,
        quasi=((date(2023, 8, 15), date(2024, 2, 15)), (date(2024, 2, 15), date(2024, 8, 15))),
    )
    with pricing_context(50):
        assert abs(f_lf[0].pf - Decimal(expected_pf_lf.numerator) / Decimal(expected_pf_lf.denominator)) <= Decimal("1E-48")

    # 5. Short last stub and long last stub
    ts_sl = _make_ts(
        issue=date(2024, 2, 15),
        maturity=date(2025, 4, 15),
        freq=2,
        day_count=DayCount.ACT_ACT_ICMA,
        stub=StubType.SHORT_LAST,
    )
    p_sl = build_schedule(ts_sl, cal)
    assert p_sl[-1].is_stub is True
    assert p_sl[-1].accrual_start == date(2025, 2, 15)

    ts_ll = _make_ts(
        issue=date(2024, 2, 15),
        maturity=date(2025, 4, 15),
        freq=2,
        day_count=DayCount.ACT_ACT_ICMA,
        stub=StubType.LONG_LAST,
    )
    p_ll = build_schedule(ts_ll, cal)
    assert p_ll[-1].is_stub is True
    assert p_ll[-1].accrual_start == date(2024, 8, 15)


def test_final_day_and_zero_time_vectors() -> None:
    """Final day uses compounded street convention (1+y/f)^(-tau); 30/360 BOND 30->31 gives tau=0."""
    cfg = EngineConfig()
    cal = Calendar()

    # ACT/ACT ICMA settle = maturity - 1
    ts_act = _make_ts(
        issue=date(2025, 5, 15),
        maturity=date(2026, 5, 15),
        freq=2,
        rate=Decimal("0.06"),
        day_count=DayCount.ACT_ACT_ICMA,
    )
    p_act = build_schedule(ts_act, cal)
    f_act = build_cashflows(ts_act, p_act)
    settle_act = ts_act.maturity - timedelta(days=1)
    v_act = settlement_view(ts_act, f_act, p_act, settle_act)
    y = Decimal("0.05")
    res_act = price_from_quote(ts_act, v_act, BondQuote(isin=ts_act.isin, basis=QuoteBasis.YIELD, value=y), None, cfg)

    tau_frac = oracle_period_fraction(settle_act, ts_act.maturity, "ACT/ACT ICMA", freq=2, quasi=p_act[-1].quasi)
    cpn_frac = Fraction(100) * Fraction(6, 100) * Fraction(1, 2)
    acc_frac = Fraction(100) * Fraction(6, 100) * oracle_year_fraction(p_act[-1].accrual_start, settle_act, "ACT/ACT ICMA", freq=2, quasi=p_act[-1].quasi)
    dirty_frac = (Fraction(100) + cpn_frac) * oracle_pow(Fraction(1) + Fraction(5, 100) / 2, -tau_frac)
    assert abs(res_act.dirty - fraction_to_grid(dirty_frac, 16)) <= ORACLE_PRICE_TOL
    assert abs(res_act.clean - fraction_to_grid(dirty_frac - acc_frac, 16)) <= ORACLE_PRICE_TOL

    # 30/360 BOND settle=30th, maturity=31st -> tau == 0
    ts_30 = _make_ts(
        isin="US0000000009",
        issue=date(2025, 3, 31),
        maturity=date(2026, 3, 31),
        freq=2,
        rate=Decimal("0.06"),
        day_count=DayCount.THIRTY_360_BOND,
    )
    p_30 = build_schedule(ts_30, cal)
    f_30 = build_cashflows(ts_30, p_30)
    v_30 = settlement_view(ts_30, f_30, p_30, date(2026, 3, 30))
    assert v_30.tau == (Decimal("0"),)
    res_30_y = price_from_quote(ts_30, v_30, BondQuote(isin=ts_30.isin, basis=QuoteBasis.YIELD, value=y), None, cfg)
    assert res_30_y.dirty == Decimal("103.0000000000000000")
    assert res_30_y.modified == Decimal("0")
    assert res_30_y.solver.status == SolverStatus.YIELD_UNDEFINED

    res_30_p = price_from_quote(ts_30, v_30, BondQuote(isin=ts_30.isin, basis=QuoteBasis.DIRTY, value=Decimal("103")), None, cfg)
    assert res_30_p.ytm is None
    assert res_30_p.solver.status == SolverStatus.YIELD_UNDEFINED


def test_ex_div_step_up_curve_and_solver_vectors() -> None:
    """Verify ex-div coupon drop, interior step-up accrual, curve Z-spread, and Brent fallback."""
    cfg = EngineConfig()
    cal = Calendar()

    # Ex-div boundary
    ts_ex = _make_ts(
        issue=date(2025, 1, 15),
        maturity=date(2027, 1, 15),
        freq=2,
        rate=Decimal("0.08"),
        day_count=DayCount.ACT_ACT_ICMA,
        lag=Lag(ex_div_days=5, payment_lag_days=0),
    )
    p_ex = build_schedule(ts_ex, cal)
    f_ex = build_cashflows(ts_ex, p_ex)
    ex_dt = p_ex[0].ex_date
    assert ex_dt is not None
    v_cum = settlement_view(ts_ex, f_ex, p_ex, ex_dt - timedelta(days=1))
    v_ex = settlement_view(ts_ex, f_ex, p_ex, ex_dt)
    assert v_cum.ex_div is False and v_cum.accrued > 0
    assert v_ex.ex_div is True and v_ex.accrued < 0
    r_ex = price_from_quote(ts_ex, v_ex, BondQuote(isin=ts_ex.isin, basis=QuoteBasis.YIELD, value=Decimal("0.05")), None, cfg)
    assert r_ex.clean + r_ex.accrued == r_ex.dirty

    # Step-up inside period
    ts_step = _make_ts(
        issue=date(2025, 1, 1),
        maturity=date(2026, 1, 1),
        freq=1,
        coupon_type=CouponType.STEP,
        rate=Decimal("0.04"),
        steps=(RateStep(start=date(2025, 7, 1), rate=Decimal("0.08")),),
        day_count=DayCount.ACT_365F,
    )
    p_step = build_schedule(ts_step, cal)
    f_step = build_cashflows(ts_step, p_step)
    with pricing_context(50):
        expected_cpn = Decimal("1000") * (Decimal("0.04") * Decimal(181) / Decimal(365) + Decimal("0.08") * Decimal(184) / Decimal(365))
        assert abs(f_step[0].coupon - expected_cpn) <= Decimal("1E-45")

    # Zero curve and Z-spread
    settle = date(2025, 1, 15)
    yc = YieldCurve(
        as_of=settle,
        pillars_t=(Decimal("0.5"), Decimal("1"), Decimal("2")),
        zero_rates=(Decimal("0.04"), Decimal("0.045"), Decimal("0.05")),
        interpolation=Interpolation.LINEAR_ZERO,
    )
    dc = DiscountCurve(yc)
    with pricing_context(50):
        assert abs(dc.zero_rate(Decimal("0.75")) - Decimal("0.0425")) <= Decimal("1E-48")
        assert abs(dc.df(Decimal("0")) - Decimal("1")) == 0
    v_curve = settlement_view(ts_ex, f_ex, p_ex, settle)
    res_z = price_from_quote(
        ts_ex,
        v_curve,
        BondQuote(isin=ts_ex.isin, basis=QuoteBasis.Z_SPREAD, value=Decimal("0.01")),
        dc,
        cfg,
        settle_date=settle,
    )
    assert res_z.ytm is not None
    assert res_z.solver.residual <= DECIMAL_YTM_FTOL

    # Solver round-trip & risk analytic vs finite difference
    y_target = Decimal("-0.015")
    p_target = dirty_from_yield(v_curve, y_target, ts_ex.freq)
    res_rt = price_from_quote(
        ts_ex,
        v_curve,
        BondQuote(isin=ts_ex.isin, basis=QuoteBasis.DIRTY, value=p_target),
        None,
        cfg,
    )
    assert res_rt.ytm is not None
    with pricing_context(50):
        assert abs(res_rt.ytm - y_target) <= Decimal("1E-15")
        rm = risk_measures(v_curve, y_target, ts_ex.freq)
        h = Decimal("1E-4")
        fd_conv = (delta_price_exact(v_curve, y_target, h, ts_ex.freq) + delta_price_exact(v_curve, y_target, -h, ts_ex.freq)) / (h * h * p_target)
        assert abs(rm.convexity - fd_conv) / abs(rm.convexity) <= Decimal("1E-6")

    # Force Brent fallback with tight Newton iter cap
    cfg_brent = EngineConfig(newton_max_iter=1)
    res_brent = price_from_quote(
        ts_ex,
        v_curve,
        BondQuote(isin=ts_ex.isin, basis=QuoteBasis.CLEAN, value=Decimal("75")),
        None,
        cfg_brent,
    )
    assert res_brent.solver.status == SolverStatus.CONVERGED_BRENT
    assert res_brent.solver.used_fallback is True
    assert res_brent.solver.residual <= DECIMAL_YTM_FTOL
