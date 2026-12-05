"""Deterministic Hypothesis strategies for bond term sheets, quotes, curves, and demand."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import strategies as st

from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.demand import DemandCurveParams
from yubi_bond.contracts.market import BondQuote, MarketSnapshot
from yubi_bond.contracts.termsheet import AmortStep, BondTermSheet, Lag, RateStep
from yubi_bond.enums import (
    BDC,
    CouponType,
    DayCount,
    DemandModel,
    Interpolation,
    QuoteBasis,
    StubType,
)
from yubi_bond.schedule import add_months

BASE_VALUE_DATE = date(2026, 12, 5)


@st.composite
def valid_bond_and_quote(draw: st.DrawFn) -> tuple[BondTermSheet, BondQuote, YieldCurve]:
    """Generate a valid BondTermSheet, BondQuote, and YieldCurve using integer Decimal scaling."""
    dc = draw(st.sampled_from(list(DayCount)))
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    bdc = draw(st.sampled_from(list(BDC)))
    eom = draw(st.booleans())
    ctype = draw(st.sampled_from([CouponType.FIXED, CouponType.ZERO, CouponType.STEP]))

    n_back = draw(st.integers(min_value=1, max_value=4))
    n_fwd = draw(st.integers(min_value=1, max_value=20))
    step_m = 12 // freq

    # Align anchor near BASE_VALUE_DATE or offset for mid-period / stub coverage
    use_stub = draw(st.booleans())
    anchor_offset = draw(st.integers(min_value=0, max_value=25))
    anchor = BASE_VALUE_DATE + timedelta(days=anchor_offset)
    if eom and draw(st.booleans()):
        anchor = date(2026, 12, 31)

    maturity = add_months(anchor, n_fwd * step_m, eom=eom)
    if use_stub:
        stub = draw(st.sampled_from([StubType.SHORT_FIRST, StubType.LONG_FIRST]))
        stub_extra = draw(st.integers(min_value=3, max_value=25))
        if stub == StubType.SHORT_FIRST:
            issue = add_months(anchor, -1 * step_m, eom=eom) + timedelta(days=stub_extra)
        else:
            issue = add_months(anchor, -2 * step_m, eom=eom) + timedelta(days=stub_extra)
        if issue >= BASE_VALUE_DATE:
            issue = BASE_VALUE_DATE - timedelta(days=15)
            stub = StubType.SHORT_FIRST
            maturity = add_months(BASE_VALUE_DATE + timedelta(days=45), n_fwd * step_m, eom=eom)
    else:
        stub = StubType.NONE
        issue = add_months(maturity, -(n_back + n_fwd) * step_m, eom=eom)
        if issue >= BASE_VALUE_DATE:
            issue = add_months(BASE_VALUE_DATE, -step_m, eom=eom)
            maturity = add_months(issue, (n_fwd + 1) * step_m, eom=eom)

    face = Decimal(draw(st.integers(min_value=100, max_value=10000)))
    cpn_bps = 0 if ctype == CouponType.ZERO else draw(st.integers(min_value=50, max_value=1200))
    rate = Decimal(cpn_bps).scaleb(-4)
    steps: tuple[RateStep, ...] = ()
    if ctype == CouponType.STEP:
        step_bps = draw(st.integers(min_value=100, max_value=1500))
        steps = (
            RateStep(start=issue, rate=rate),
            RateStep(start=BASE_VALUE_DATE + timedelta(days=180), rate=Decimal(step_bps).scaleb(-4)),
        )

    ex_div = draw(st.sampled_from([0, 0, 5]))
    pay_lag = draw(st.sampled_from([0, 2]))
    idx_tag = draw(st.integers(min_value=1, max_value=999999))
    isin = f"HY{idx_tag:010d}"

    ts = BondTermSheet(
        isin=isin,
        ccy="USD",
        face=face,
        issue=issue,
        maturity=maturity,
        coupon_type=ctype,
        rate=rate,
        steps=steps,
        freq=freq,
        day_count=dc,
        bdc=bdc,
        eom=eom,
        stub=stub,
        lag=Lag(ex_div_days=ex_div, payment_lag_days=pay_lag),
    )

    basis = draw(st.sampled_from([QuoteBasis.YIELD, QuoteBasis.CLEAN, QuoteBasis.DIRTY, QuoteBasis.Z_SPREAD]))
    if basis == QuoteBasis.YIELD:
        q_val = Decimal(draw(st.integers(min_value=-200, max_value=2000))).scaleb(-4)
    elif basis == QuoteBasis.CLEAN:
        q_val = Decimal(draw(st.integers(min_value=6000, max_value=13000))).scaleb(-2)
    elif basis == QuoteBasis.DIRTY:
        q_val = Decimal(draw(st.integers(min_value=6500, max_value=13500))).scaleb(-2)
    else:
        q_val = Decimal(draw(st.integers(min_value=-100, max_value=400))).scaleb(-4)

    interp = draw(st.sampled_from([Interpolation.LOG_LINEAR_DF, Interpolation.LINEAR_ZERO]))
    curve = YieldCurve(
        as_of=BASE_VALUE_DATE,
        pillars_t=(Decimal("0.5"), Decimal("2"), Decimal("10"), Decimal("30")),
        zero_rates=(Decimal("0.04"), Decimal("0.045"), Decimal("0.05"), Decimal("0.052")),
        interpolation=interp,
    )
    quote = BondQuote(isin=isin, basis=basis, value=q_val)
    return ts, quote, curve


@st.composite
def valid_demand_params(draw: st.DrawFn, isin: str = "HY0000000001") -> DemandCurveParams:
    """Generate valid positive-slope DemandCurveParams across all three models."""
    model = draw(st.sampled_from(list(DemandModel)))
    q0 = Decimal(draw(st.integers(min_value=500, max_value=5000)))
    y0 = Decimal(draw(st.integers(min_value=100, max_value=900))).scaleb(-4)
    supply_mult = Decimal(draw(st.integers(min_value=50, max_value=150))).scaleb(-2)
    supply = (q0 * supply_mult).quantize(Decimal("1"))
    if supply <= 0:
        supply = Decimal("100")

    if model == DemandModel.LOG_LINEAR:
        beta = Decimal(draw(st.integers(min_value=1, max_value=40)))
        return DemandCurveParams(
            isin=isin,
            model=model,
            q0=q0,
            y0=y0,
            beta=beta,
            supply_qty=supply,
        )
    if model == DemandModel.LOGISTIC:
        beta = Decimal(draw(st.integers(min_value=1, max_value=40)))
        q_max = q0 * Decimal(draw(st.integers(min_value=2, max_value=5)))
        supply = min(supply, q_max - Decimal("10"))
        return DemandCurveParams(
            isin=isin,
            model=model,
            q0=q0,
            y0=y0,
            beta=beta,
            q_max=q_max,
            supply_qty=supply,
        )
    eta = Decimal(draw(st.integers(min_value=1, max_value=200))).scaleb(-1)
    return DemandCurveParams(
        isin=isin,
        model=model,
        q0=q0,
        y0=y0,
        eta=eta,
        supply_qty=supply,
    )
