"""Strict JSON loading, canonical serialization, atomic writes, and hashing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from yubi_bond.config import EngineConfig
from yubi_bond.contracts.common import wrap_validation_error
from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.demand import Bid, DemandCurveParams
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
from yubi_bond.exceptions import DataContractError
from yubi_bond.schedule import add_months


def _reject_json_float(token: str) -> Any:
    raise DataContractError(
        f"JSON float literal rejected: {token!r}; encode numeric values as strings or integers",
        context={"token": token},
    )


def _loads_strict(text: str) -> Any:
    try:
        return json.loads(
            text,
            parse_float=_reject_json_float,
            parse_constant=_reject_json_float,
        )
    except DataContractError:
        raise
    except json.JSONDecodeError as exc:
        raise DataContractError(
            f"Invalid JSON payload: {exc.msg}",
            context={"pos": str(exc.pos)},
        ) from None


def parse_term_sheet(raw: Mapping[str, Any] | str) -> BondTermSheet:
    """Strictly parse and validate a BondTermSheet from a mapping or JSON string."""
    data = _loads_strict(raw) if isinstance(raw, str) else raw
    if not isinstance(data, Mapping):
        raise DataContractError("BondTermSheet payload must be a JSON object")
    try:
        return BondTermSheet.model_validate(data)
    except ValidationError as exc:
        isin = data.get("isin") if isinstance(data.get("isin"), str) else None
        raise wrap_validation_error(exc, isin=isin) from None


def parse_market_snapshot(raw: Mapping[str, Any] | str) -> MarketSnapshot:
    """Strictly parse and validate a MarketSnapshot from a mapping or JSON string."""
    data = _loads_strict(raw) if isinstance(raw, str) else raw
    if not isinstance(data, Mapping):
        raise DataContractError("MarketSnapshot payload must be a JSON object")
    try:
        return MarketSnapshot.model_validate(data)
    except ValidationError as exc:
        raise wrap_validation_error(exc) from None


def load_inputs(directory: Path) -> tuple[tuple[BondTermSheet, ...], MarketSnapshot]:
    """Load term_sheets.json and market_snapshot.json from directory."""
    ts_path = directory / "term_sheets.json"
    mkt_path = directory / "market_snapshot.json"
    if not ts_path.exists() or not mkt_path.exists():
        raise DataContractError(
            "Missing term_sheets.json or market_snapshot.json",
            context={"directory": str(directory)},
        )
    raw_ts = _loads_strict(ts_path.read_text(encoding="utf-8"))
    if not isinstance(raw_ts, list):
        raise DataContractError("term_sheets.json must contain a JSON array")
    terms = tuple(parse_term_sheet(item) for item in raw_ts)
    snapshot = parse_market_snapshot(mkt_path.read_text(encoding="utf-8"))
    return terms, snapshot


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="python")
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if hasattr(obj, "__dataclass_fields__"):
        return {k: getattr(obj, k) for k in obj.__dataclass_fields__}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json(obj: object) -> str:
    """Serialize obj deterministically with sorted keys and Decimals as strings."""
    return json.dumps(
        obj,
        default=_json_default,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_of(obj: object) -> str:
    """Return lowercase hex SHA-256 of canonical_json(obj)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, obj: object) -> None:
    """Atomically write canonical JSON to path using a temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(obj)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if hasattr(os, "chmod"):
            os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _dec_bps(bps: int) -> Decimal:
    return Decimal(bps).scaleb(-4)


def generate_sample(cfg: EngineConfig) -> tuple[tuple[BondTermSheet, ...], MarketSnapshot]:
    """Generate a deterministic seeded portfolio covering all conventions and regimes."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(cfg.seed)))
    vd = cfg.value_date
    n = cfg.n_sample_bonds

    all_dcs = (
        DayCount.ACT_ACT_ICMA,
        DayCount.ACT_ACT_ISDA,
        DayCount.ACT_365F,
        DayCount.ACT_360,
        DayCount.THIRTY_360_BOND,
        DayCount.THIRTY_E_360,
        DayCount.THIRTY_360_US,
    )
    all_freqs = (1, 2, 4, 12)
    all_bdcs = (BDC.UNADJUSTED, BDC.FOLLOWING, BDC.MODIFIED_FOLLOWING, BDC.PRECEDING)

    terms: list[BondTermSheet] = []
    quotes: list[BondQuote] = []

    def _add(ts: BondTermSheet, basis: QuoteBasis, val: Decimal) -> None:
        terms.append(ts)
        quotes.append(BondQuote(isin=ts.isin, basis=basis, value=val))

    # 0: Eligible par bullet on coupon date (ACT/ACT ICMA, settle == coupon date)
    _add(
        BondTermSheet(
            isin="YB0000000001",
            ccy="USD",
            face=Decimal("1000"),
            issue=add_months(vd, -12, eom=False),
            maturity=add_months(vd, 36, eom=False),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.055"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        ),
        QuoteBasis.YIELD,
        Decimal("0.055"),
    )
    # 1: Zero coupon (freq=0, annual compounding)
    _add(
        BondTermSheet(
            isin="YB0000000002",
            ccy="EUR",
            face=Decimal("1000"),
            issue=add_months(vd, -12, eom=False),
            maturity=add_months(vd, 60, eom=False),
            coupon_type=CouponType.ZERO,
            rate=Decimal("0"),
            freq=0,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.FOLLOWING,
        ),
        QuoteBasis.YIELD,
        Decimal("0.04"),
    )
    # 2: 100Y ultra-long monthly bond (1200 periods)
    _add(
        BondTermSheet(
            isin="YB0000000003",
            ccy="USD",
            face=Decimal("1000"),
            issue=vd,
            maturity=add_months(vd, 1200, eom=False),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.045"),
            freq=12,
            day_count=DayCount.THIRTY_360_US,
            bdc=BDC.UNADJUSTED,
        ),
        QuoteBasis.YIELD,
        Decimal("0.042"),
    )
    # 3: Negative yield sovereign
    _add(
        BondTermSheet(
            isin="YB0000000004",
            ccy="EUR",
            face=Decimal("1000"),
            issue=add_months(vd, -12, eom=False),
            maturity=add_months(vd, 48, eom=False),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.005"),
            freq=1,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.MODIFIED_FOLLOWING,
        ),
        QuoteBasis.YIELD,
        Decimal("-0.015"),
    )
    # 4: Leap/EOM schedule
    _add(
        BondTermSheet(
            isin="YB0000000005",
            ccy="GBP",
            face=Decimal("1000"),
            issue=date(2024, 2, 29),
            maturity=date(2029, 2, 28),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.04"),
            freq=2,
            day_count=DayCount.ACT_ACT_ISDA,
            bdc=BDC.UNADJUSTED,
            eom=True,
        ),
        QuoteBasis.CLEAN,
        Decimal("98.5"),
    )
    # 5: Odd short first stub
    _add(
        BondTermSheet(
            isin="YB0000000006",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2026, 7, 15),
            maturity=date(2029, 5, 15),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.06"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.FOLLOWING,
            stub=StubType.SHORT_FIRST,
        ),
        QuoteBasis.DIRTY,
        Decimal("102.25"),
    )
    # 6: Amortizing bond
    _add(
        BondTermSheet(
            isin="YB0000000007",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2026, 6, 1),
            maturity=date(2029, 6, 1),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=1,
            day_count=DayCount.ACT_365F,
            bdc=BDC.UNADJUSTED,
            amort=(
                AmortStep(date=date(2027, 6, 1), pct_of_face=Decimal("25")),
                AmortStep(date=date(2028, 6, 1), pct_of_face=Decimal("25")),
            ),
        ),
        QuoteBasis.YIELD,
        Decimal("0.052"),
    )
    # 7: Step-up bond (Z_SPREAD)
    _add(
        BondTermSheet(
            isin="YB0000000008",
            ccy="USD",
            face=Decimal("1000"),
            issue=date(2026, 1, 1),
            maturity=date(2030, 1, 1),
            coupon_type=CouponType.STEP,
            rate=Decimal("0.03"),
            steps=(
                RateStep(start=date(2026, 1, 1), rate=Decimal("0.03")),
                RateStep(start=date(2028, 1, 1), rate=Decimal("0.06")),
            ),
            freq=2,
            day_count=DayCount.ACT_360,
            bdc=BDC.PRECEDING,
        ),
        QuoteBasis.Z_SPREAD,
        Decimal("0.012"),
    )
    # 8: Ex-dividend window (vd inside ex-div window before 2026-12-10)
    _add(
        BondTermSheet(
            isin="YB0000000009",
            ccy="GBP",
            face=Decimal("1000"),
            issue=date(2025, 12, 10),
            maturity=date(2028, 12, 10),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.07"),
            freq=2,
            day_count=DayCount.THIRTY_E_360,
            bdc=BDC.UNADJUSTED,
            lag=Lag(ex_div_days=6, payment_lag_days=1),
        ),
        QuoteBasis.YIELD,
        Decimal("0.06"),
    )
    # 9: Settlement on issue
    _add(
        BondTermSheet(
            isin="YB0000000010",
            ccy="USD",
            face=Decimal("1000"),
            issue=vd,
            maturity=add_months(vd, 24, eom=False),
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=4,
            day_count=DayCount.THIRTY_360_BOND,
            bdc=BDC.UNADJUSTED,
        ),
        QuoteBasis.CLEAN,
        Decimal("100"),
    )
    # 10: Settlement on maturity (MATURED)
    _add(
        BondTermSheet(
            isin="YB0000000011",
            ccy="USD",
            face=Decimal("1000"),
            issue=add_months(vd, -24, eom=False),
            maturity=vd,
            coupon_type=CouponType.FIXED,
            rate=Decimal("0.05"),
            freq=2,
            day_count=DayCount.ACT_ACT_ICMA,
            bdc=BDC.UNADJUSTED,
        ),
        QuoteBasis.YIELD,
        Decimal("0.05"),
    )

    while len(terms) < n:
        idx = len(terms)
        dc = all_dcs[idx % len(all_dcs)]
        freq = all_freqs[idx % len(all_freqs)]
        bdc = all_bdcs[idx % len(all_bdcs)]
        ctype_pick = idx % 5
        back_months = int(rng.integers(1, 6)) * (12 // freq)
        fwd_years = int(rng.integers(1, 21))
        issue = add_months(vd, -back_months, eom=False)
        maturity = add_months(vd, fwd_years * 12, eom=False)
        if issue >= vd:
            issue = vd - timedelta(days=30)

        isin = f"YB{idx + 1:010d}"
        if ctype_pick == 4:
            ts = BondTermSheet(
                isin=isin,
                ccy="USD",
                face=Decimal("1000"),
                issue=issue,
                maturity=maturity,
                coupon_type=CouponType.ZERO,
                rate=Decimal("0"),
                freq=freq,
                day_count=dc,
                bdc=bdc,
            )
        else:
            cpn_bps = int(rng.integers(100, 900))
            ts = BondTermSheet(
                isin=isin,
                ccy="USD",
                face=Decimal("1000"),
                issue=issue,
                maturity=maturity,
                coupon_type=CouponType.FIXED,
                rate=_dec_bps(cpn_bps),
                freq=freq,
                day_count=dc,
                bdc=bdc,
            )

        basis_pick = idx % 4
        if basis_pick == 0:
            y_bps = int(rng.integers(-100, 1000))
            _add(ts, QuoteBasis.YIELD, _dec_bps(y_bps))
        elif basis_pick == 1:
            clean_bps = int(rng.integers(850000, 1150000))
            _add(ts, QuoteBasis.CLEAN, Decimal(clean_bps).scaleb(-4))
        elif basis_pick == 2:
            dirty_bps = int(rng.integers(860000, 1160000))
            _add(ts, QuoteBasis.DIRTY, Decimal(dirty_bps).scaleb(-4))
        else:
            z_bps = int(rng.integers(-50, 300))
            _add(ts, QuoteBasis.Z_SPREAD, _dec_bps(z_bps))

    terms = terms[:n]
    quotes = quotes[:n]

    curve = YieldCurve(
        as_of=vd,
        pillars_t=(Decimal("0.25"), Decimal("1"), Decimal("2"), Decimal("5"), Decimal("10"), Decimal("30")),
        zero_rates=(
            Decimal("0.045"),
            Decimal("0.043"),
            Decimal("0.042"),
            Decimal("0.044"),
            Decimal("0.047"),
            Decimal("0.050"),
        ),
        interpolation=Interpolation.LOG_LINEAR_DF,
    )

    shocks_dec = tuple(Decimal(s) for s in cfg.shocks_bp)
    demand_params: list[DemandCurveParams] = []
    if len(terms) >= 1:
        demand_params.append(
            DemandCurveParams(
                isin=terms[0].isin,
                model=DemandModel.LOG_LINEAR,
                q0=Decimal("1000"),
                y0=Decimal("0.055"),
                beta=Decimal("15"),
                supply_qty=Decimal("1200"),
                shocks=shocks_dec,
            )
        )
    if len(terms) >= 2:
        demand_params.append(
            DemandCurveParams(
                isin=terms[1].isin,
                model=DemandModel.LOGISTIC,
                q0=Decimal("1000"),
                y0=Decimal("0.04"),
                beta=Decimal("20"),
                q_max=Decimal("2500"),
                supply_qty=Decimal("1500"),
                shocks=shocks_dec,
            )
        )
    if len(terms) >= 3:
        demand_params.append(
            DemandCurveParams(
                isin=terms[2].isin,
                model=DemandModel.CONST_ELAST,
                q0=Decimal("1000"),
                y0=Decimal("0.042"),
                eta=Decimal("2.5"),
                supply_qty=Decimal("1100"),
                shocks=shocks_dec,
            )
        )
    if len(terms) >= 4:
        demand_params.append(
            DemandCurveParams(
                isin=terms[3].isin,
                model=DemandModel.CONST_ELAST,
                q0=Decimal("1000"),
                y0=Decimal("-0.015"),
                eta=Decimal("0"),
                supply_qty=Decimal("1200"),
                shocks=shocks_dec,
            )
        )
    if len(terms) >= 5:
        demand_params.append(
            DemandCurveParams(
                isin=terms[4].isin,
                model=DemandModel.LOGISTIC,
                q0=Decimal("1000"),
                y0=Decimal("0.04"),
                beta=Decimal("25"),
                q_max=Decimal("1500"),
                supply_qty=Decimal("2000"),
                shocks=shocks_dec,
            )
        )
    if len(terms) >= 6:
        demand_params.append(
            DemandCurveParams(
                isin=terms[5].isin,
                model=DemandModel.CONST_ELAST,
                q0=Decimal("1000"),
                y0=Decimal("0.05"),
                eta=Decimal("100"),
                supply_qty=Decimal("900"),
                order_book=(
                    Bid(yield_=Decimal("0.045"), qty=Decimal("400")),
                    Bid(yield_=Decimal("0.050"), qty=Decimal("600")),
                    Bid(yield_=Decimal("0.055"), qty=Decimal("500")),
                ),
                shocks=shocks_dec,
            )
        )

    snapshot = MarketSnapshot(
        value_date=vd,
        quotes=tuple(quotes),
        curve=curve,
        demand=tuple(demand_params),
    )
    return tuple(terms), snapshot
