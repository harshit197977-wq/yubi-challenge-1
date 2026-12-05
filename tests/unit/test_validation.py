"""Negative validation, float rejection, and deterministic error tests."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np
import pydantic
import pytest

from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import build_cashflows, settlement_view
from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.demand import DemandCurveParams
from yubi_bond.contracts.market import BondQuote, MarketSnapshot
from yubi_bond.contracts.termsheet import AmortStep, BondTermSheet, Lag, RateStep
from yubi_bond.enums import BDC, CouponType, DayCount, DemandModel, QuoteBasis, StubType
from yubi_bond.exceptions import (
    DataContractError,
    PrecisionError,
    ScheduleError,
    SolverError,
    YubiPricingError,
)
from yubi_bond.io import parse_market_snapshot, parse_term_sheet
from yubi_bond.ref.decimal_ctx import to_grid
from yubi_bond.ref.pricing import price_from_quote
from yubi_bond.config import EngineConfig
from yubi_bond.schedule import build_schedule


def _valid_ts_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "isin": "US0000000001",
        "ccy": "USD",
        "face": Decimal("1000"),
        "issue": date(2025, 1, 15),
        "first_coupon": None,
        "maturity": date(2028, 1, 15),
        "coupon_type": CouponType.FIXED,
        "rate": Decimal("0.05"),
        "steps": (),
        "freq": 2,
        "day_count": DayCount.ACT_ACT_ICMA,
        "bdc": BDC.UNADJUSTED,
        "eom": False,
        "holidays": (),
        "amort": (),
        "stub": StubType.NONE,
        "lag": Lag(),
        "redemption": Decimal("100"),
    }
    base.update(overrides)
    return base


def _valid_curve_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "as_of": date(2026, 12, 5),
        "pillars_t": (Decimal("1"), Decimal("2")),
        "zero_rates": (Decimal("0.04"), Decimal("0.05")),
    }
    base.update(overrides)
    return base


def _valid_demand_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "isin": "US0000000001",
        "model": DemandModel.LOG_LINEAR,
        "q0": Decimal("1000"),
        "y0": Decimal("0.05"),
        "beta": Decimal("10"),
        "supply_qty": Decimal("1000"),
    }
    base.update(overrides)
    return base


_MUTATION_CASES: list[tuple[str, Callable[[], Any], type[YubiPricingError], str]] = [
    (
        "maturity_eq_issue",
        lambda: BondTermSheet(**_valid_ts_dict(maturity=date(2025, 1, 15))),
        DataContractError,
        "maturity",
    ),
    (
        "maturity_lt_issue",
        lambda: BondTermSheet(**_valid_ts_dict(maturity=date(2024, 1, 15))),
        DataContractError,
        "maturity",
    ),
    (
        "first_coupon_gt_maturity",
        lambda: BondTermSheet(**_valid_ts_dict(first_coupon=date(2029, 1, 15))),
        DataContractError,
        "first_coupon",
    ),
    (
        "first_coupon_lt_issue",
        lambda: BondTermSheet(**_valid_ts_dict(first_coupon=date(2024, 1, 15))),
        DataContractError,
        "first_coupon",
    ),
    (
        "first_coupon_eq_issue",
        lambda: BondTermSheet(**_valid_ts_dict(first_coupon=date(2025, 1, 15))),
        DataContractError,
        "first_coupon",
    ),
    (
        "face_zero",
        lambda: BondTermSheet(**_valid_ts_dict(face=Decimal("0"))),
        DataContractError,
        "face",
    ),
    (
        "face_negative",
        lambda: BondTermSheet(**_valid_ts_dict(face=Decimal("-100"))),
        DataContractError,
        "face",
    ),
    (
        "face_nan_decimal",
        lambda: BondTermSheet(**_valid_ts_dict(face=Decimal("NaN"))),
        DataContractError,
        "face",
    ),
    (
        "face_inf_str",
        lambda: BondTermSheet(**_valid_ts_dict(face="Infinity")),
        DataContractError,
        "face",
    ),
    (
        "face_python_float",
        lambda: BondTermSheet(**_valid_ts_dict(face=1000.0)),
        DataContractError,
        "face",
    ),
    (
        "rate_numpy_float64",
        lambda: BondTermSheet(**_valid_ts_dict(rate=np.float64(0.05))),
        DataContractError,
        "rate",
    ),
    (
        "day_count_invalid",
        lambda: BondTermSheet(**_valid_ts_dict(day_count="ACT/999")),
        DataContractError,
        "day_count",
    ),
    (
        "day_count_empty",
        lambda: BondTermSheet(**_valid_ts_dict(day_count="")),
        DataContractError,
        "day_count",
    ),
    (
        "day_count_none",
        lambda: BondTermSheet(**_valid_ts_dict(day_count=None)),
        DataContractError,
        "day_count",
    ),
    (
        "freq_zero_fixed",
        lambda: BondTermSheet(**_valid_ts_dict(freq=0)),
        DataContractError,
        "freq",
    ),
    (
        "freq_5",
        lambda: BondTermSheet(**_valid_ts_dict(freq=5)),
        DataContractError,
        "freq",
    ),
    (
        "freq_neg",
        lambda: BondTermSheet(**_valid_ts_dict(freq=-1)),
        DataContractError,
        "freq",
    ),
    (
        "negative_coupon_rate",
        lambda: BondTermSheet(**_valid_ts_dict(rate=Decimal("-0.01"))),
        DataContractError,
        "rate",
    ),
    (
        "zero_nonzero_rate",
        lambda: BondTermSheet(**_valid_ts_dict(coupon_type=CouponType.ZERO, rate=Decimal("0.01"))),
        DataContractError,
        "rate",
    ),
    (
        "step_empty",
        lambda: BondTermSheet(**_valid_ts_dict(coupon_type=CouponType.STEP, steps=())),
        DataContractError,
        "steps",
    ),
    (
        "step_non_monotonic",
        lambda: BondTermSheet(
            **_valid_ts_dict(
                coupon_type=CouponType.STEP,
                steps=(
                    RateStep(start=date(2026, 1, 1), rate=Decimal("0.05")),
                    RateStep(start=date(2025, 6, 1), rate=Decimal("0.06")),
                ),
            )
        ),
        DataContractError,
        "steps.1.start",
    ),
    (
        "amort_gt_100",
        lambda: BondTermSheet(
            **_valid_ts_dict(
                amort=(
                    AmortStep(date=date(2026, 1, 15), pct_of_face=Decimal("60")),
                    AmortStep(date=date(2027, 1, 15), pct_of_face=Decimal("50")),
                )
            )
        ),
        DataContractError,
        "amort",
    ),
    (
        "curve_non_monotonic",
        lambda: YieldCurve(**_valid_curve_dict(pillars_t=(Decimal("2"), Decimal("1")))),
        DataContractError,
        "pillars_t.1",
    ),
    (
        "curve_duplicate",
        lambda: YieldCurve(**_valid_curve_dict(pillars_t=(Decimal("1"), Decimal("1")))),
        DataContractError,
        "pillars_t.1",
    ),
    (
        "curve_both_arrays",
        lambda: YieldCurve(
            **_valid_curve_dict(discount_factors=(Decimal("0.96"), Decimal("0.90")))
        ),
        DataContractError,
        "zero_rates",
    ),
    (
        "curve_neither_array",
        lambda: YieldCurve(**_valid_curve_dict(zero_rates=None, discount_factors=None)),
        DataContractError,
        "zero_rates",
    ),
    (
        "curve_df_non_positive",
        lambda: YieldCurve(
            **_valid_curve_dict(
                zero_rates=None,
                discount_factors=(Decimal("0.95"), Decimal("0")),
            )
        ),
        DataContractError,
        "discount_factors.1",
    ),
    (
        "demand_beta_negative",
        lambda: DemandCurveParams(**_valid_demand_dict(beta=Decimal("-1"))),
        DataContractError,
        "beta",
    ),
    (
        "demand_eta_negative",
        lambda: DemandCurveParams(
            **_valid_demand_dict(model=DemandModel.CONST_ELAST, beta=None, eta=Decimal("-0.5"))
        ),
        DataContractError,
        "eta",
    ),
    (
        "demand_q_max_non_positive",
        lambda: DemandCurveParams(
            **_valid_demand_dict(model=DemandModel.LOGISTIC, q_max=Decimal("0"))
        ),
        DataContractError,
        "q_max",
    ),
    (
        "snapshot_curve_date_mismatch",
        lambda: MarketSnapshot(
            value_date=date(2026, 12, 4),
            quotes=(BondQuote(isin="US0000000001", basis=QuoteBasis.YIELD, value=Decimal("0.05")),),
            curve=YieldCurve(**_valid_curve_dict()),
        ),
        DataContractError,
        "curve.as_of",
    ),
]


@pytest.mark.parametrize("name,factory,expected_cls,expected_field", _MUTATION_CASES)
def test_contract_failure_injection_deterministic(
    name: str,
    factory: Callable[[], Any],
    expected_cls: type[YubiPricingError],
    expected_field: str,
) -> None:
    """Every contract mutation raises exact YubiPricingError subclass deterministically."""
    _ = name
    with pytest.raises(expected_cls) as exc1:
        factory()
    with pytest.raises(expected_cls) as exc2:
        factory()

    assert isinstance(exc1.value, YubiPricingError)
    assert exc1.value.context.get("field") == expected_field
    triple1 = (type(exc1.value), exc1.value.isin, str(exc1.value), exc1.value.context)
    triple2 = (type(exc2.value), exc2.value.isin, str(exc2.value), exc2.value.context)
    assert triple1 == triple2


def test_schedule_and_settlement_errors() -> None:
    """Incompatible stubs, off-grid amort, and out-of-range settlement raise ScheduleError."""
    cal = Calendar()
    ts_stub_mismatch = BondTermSheet(
        **_valid_ts_dict(issue=date(2025, 2, 1), maturity=date(2028, 1, 15), stub=StubType.NONE)
    )
    with pytest.raises(ScheduleError) as e1:
        build_schedule(ts_stub_mismatch, cal)
    assert e1.value.isin == "US0000000001"

    ts_off_amort = BondTermSheet(
        **_valid_ts_dict(amort=(AmortStep(date=date(2026, 3, 1), pct_of_face=Decimal("50")),))
    )
    periods = build_schedule(ts_off_amort, cal)
    with pytest.raises(ScheduleError) as e2:
        build_cashflows(ts_off_amort, periods)
    assert e2.value.isin == "US0000000001"

    ts_ok = BondTermSheet(**_valid_ts_dict())
    p_ok = build_schedule(ts_ok, cal)
    f_ok = build_cashflows(ts_ok, p_ok)
    with pytest.raises(ScheduleError) as e3:
        settlement_view(ts_ok, f_ok, p_ok, date(2029, 1, 1))
    assert e3.value.isin == "US0000000001"


def test_solver_and_precision_errors() -> None:
    """Unreachable price raises SolverError; magnitude breach raises PrecisionError."""
    cfg = EngineConfig()
    cal = Calendar()
    ts = BondTermSheet(**_valid_ts_dict())
    p = build_schedule(ts, cal)
    f = build_cashflows(ts, p)
    v = settlement_view(ts, f, p, date(2026, 1, 15))

    with pytest.raises(SolverError):
        price_from_quote(ts, v, BondQuote(isin=ts.isin, basis=QuoteBasis.DIRTY, value=Decimal("0")), None, cfg)
    with pytest.raises(SolverError):
        price_from_quote(ts, v, BondQuote(isin=ts.isin, basis=QuoteBasis.DIRTY, value=Decimal("-5")), None, cfg)
    with pytest.raises(PrecisionError):
        to_grid(Decimal("1E13"), cfg.output_grid)


def test_no_raw_pydantic_or_value_error_escapes_io_boundary() -> None:
    """Public IO parsers and models wrap ValidationError/JSON floats into DataContractError."""
    json_with_float = (
        '{"isin":"US0000000001","ccy":"USD","face":1000.0,"issue":"2025-01-15",'
        '"maturity":"2028-01-15","coupon_type":"FIXED","rate":"0.05","freq":2,'
        '"day_count":"ACT/ACT ICMA","bdc":"UNADJUSTED"}'
    )
    for bad_call in (
        lambda: parse_term_sheet(json_with_float),
        lambda: parse_term_sheet({"isin": "US0000000001", "extra_field": 1}),
        lambda: parse_market_snapshot('{"value_date":"2026-12-05","quotes":[],"curve":{"as_of":"2026-12-05","pillars_t":["1"],"zero_rates":[0.04]}}'),
    ):
        try:
            bad_call()
            pytest.fail("Expected DataContractError")
        except DataContractError:
            pass
        except (pydantic.ValidationError, ValueError) as leaked:
            pytest.fail(f"Raw {type(leaked).__name__} escaped public boundary: {leaked}")

    ts = BondTermSheet(**_valid_ts_dict())
    with pytest.raises(DataContractError):
        ts.face = Decimal("500")  # type: ignore[misc]
