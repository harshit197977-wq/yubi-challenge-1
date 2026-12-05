"""Orchestration across Decimal reference and Numba fast paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
import math

import numpy as np
from numpy.typing import NDArray

from yubi_bond.calendars import Calendar
from yubi_bond.cashflows import SettlementView, build_cashflows, settlement_view
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.market import BondQuote, MarketSnapshot
from yubi_bond.contracts.results import PricingResult, SolverMeta
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.curves import DiscountCurve
from yubi_bond.enums import PricingPath, QuoteBasis, SolverStatus
from yubi_bond.exceptions import DataContractError, SolverError
from yubi_bond.fast.curve import curve_price_batch
from yubi_bond.fast.kernels import price_batch_kernel, risk_batch_kernel
from yubi_bond.fast.packing import (
    QB_CLEAN,
    QB_DIRTY,
    QB_YIELD,
    QB_Z_SPREAD,
    PackedBatch,
    STATUS_CONVERGED_BRENT,
    STATUS_CONVERGED_NEWTON,
    STATUS_FAILED,
    STATUS_MATURED,
    STATUS_QUOTED,
    STATUS_YIELD_UNDEFINED,
)
from yubi_bond.fast.solver import solve_batch
from yubi_bond.ref.decimal_ctx import pricing_context, to_grid
from yubi_bond.ref.pricing import price_from_quote
from yubi_bond.schedule import build_schedule


@dataclass(frozen=True, slots=True)
class PreparedBond:
    terms: BondTermSheet
    quote: BondQuote
    view: SettlementView


@dataclass(frozen=True, slots=True)
class FastArrays:
    dirty: NDArray[np.float64]
    clean: NDArray[np.float64]
    accrued: NDArray[np.float64]
    ytm: NDArray[np.float64]
    mac_duration: NDArray[np.float64]
    mod_duration: NDArray[np.float64]
    convexity: NDArray[np.float64]
    dv01: NDArray[np.float64]
    iters: NDArray[np.int32]
    status: NDArray[np.int8]
    used_fallback: NDArray[np.bool_]


def prepare(
    terms: Sequence[BondTermSheet],
    market: MarketSnapshot,
    cfg: EngineConfig,
) -> tuple[PreparedBond, ...]:
    """Validate portfolio alignment and construct schedules, cash flows, and settlement views."""
    quote_by_isin: dict[str, BondQuote] = {q.isin: q for q in market.quotes}
    seen: set[str] = set()
    prepared: list[PreparedBond] = []

    for ts in terms:
        if ts.isin in seen:
            raise DataContractError(f"Duplicate term sheet ISIN: {ts.isin}", isin=ts.isin)
        seen.add(ts.isin)
        quote = quote_by_isin.get(ts.isin)
        if quote is None:
            raise DataContractError(f"Missing market quote for ISIN: {ts.isin}", isin=ts.isin)
        cal = Calendar(holidays=frozenset(ts.holidays), weekend=frozenset(ts.weekend))
        periods = build_schedule(ts, cal, max_periods=cfg.max_periods)
        flows = build_cashflows(ts, periods)
        view = settlement_view(ts, flows, periods, market.value_date)
        prepared.append(PreparedBond(terms=ts, quote=quote, view=view))

    return tuple(prepared)


def price_reference(
    bonds: Sequence[PreparedBond],
    market: MarketSnapshot,
    cfg: EngineConfig,
) -> tuple[PricingResult, ...]:
    """Price every prepared bond on the 50-digit Decimal reference path."""
    curve = DiscountCurve(market.curve)
    return tuple(
        price_from_quote(
            b.terms,
            b.view,
            b.quote,
            curve,
            cfg,
            settle_date=market.value_date,
        )
        for b in bonds
    )


def price_fast(batch: PackedBatch, cfg: EngineConfig) -> FastArrays:
    """Execute Numba fast-path pricing, YTM solving, and risk across a PackedBatch."""
    n = len(batch.isins)
    dirty = np.empty(n, dtype=np.float64)
    clean = np.empty(n, dtype=np.float64)
    accrued = np.copy(batch.accrued)
    ytm = np.full(n, np.nan, dtype=np.float64)
    mac = np.full(n, np.nan, dtype=np.float64)
    mod = np.full(n, np.nan, dtype=np.float64)
    conv = np.full(n, np.nan, dtype=np.float64)
    dv01 = np.full(n, np.nan, dtype=np.float64)
    iters = np.zeros(n, dtype=np.int32)
    status = np.full(n, STATUS_FAILED, dtype=np.int8)
    used_fallback = np.zeros(n, dtype=np.bool_)

    if n == 0:
        return FastArrays(
            dirty=dirty,
            clean=clean,
            accrued=accrued,
            ytm=ytm,
            mac_duration=mac,
            mod_duration=mod,
            convexity=conv,
            dv01=dv01,
            iters=iters,
            status=status,
            used_fallback=used_fallback,
        )

    qb = batch.quote_basis
    qv = batch.quote_value
    freq = batch.freq

    # Fast vectorized target / x0 setup without Python loops over flows
    x_arr = np.full(n, np.nan, dtype=np.float64)
    log_target = np.full(n, np.nan, dtype=np.float64)
    is_yield = qb == QB_YIELD
    is_clean = qb == QB_CLEAN
    is_dirty = qb == QB_DIRTY
    is_zspread = qb == QB_Z_SPREAD

    if np.any(is_zspread):
        z_arr = np.where(is_zspread, qv, 0.0)
        curve_dirty = np.empty(n, dtype=np.float64)
        curve_price_batch(batch.offsets, batch.log_cf, batch.t_curve, batch.log_df, z_arr, curve_dirty)
    else:
        curve_dirty = np.empty(0, dtype=np.float64)

    # Identify active vs matured/zero-tau bonds for yield vs solve dispatch
    has_solve = np.any(is_clean | is_dirty | is_zspread)
    if has_solve:
        targets = np.empty(n, dtype=np.float64)
        for i in range(n):
            if is_clean[i]:
                targets[i] = qv[i] + accrued[i]
            elif is_dirty[i]:
                targets[i] = qv[i]
            elif is_zspread[i]:
                targets[i] = curve_dirty[i]
            else:
                targets[i] = np.nan
        # Safe log for positive targets; non-positive targets leave log_target = NaN -> STATUS_FAILED
        pos_mask = (is_clean | is_dirty | is_zspread) & (targets > 0.0)
        log_target[pos_mask] = np.log(targets[pos_mask])

        # Solve only for non-YIELD quotes; temporarily zero out YIELD bonds as NaN log_target
        solve_batch(
            batch.offsets,
            batch.log_cf,
            batch.tau,
            log_target,
            batch.guess_x,
            cfg.ytm_xtol_float,
            cfg.ytm_ftol_float,
            cfg.newton_max_iter,
            cfg.brent_max_iter,
            cfg.bracket_max_expand,
            cfg.x_abs_max,
            x_arr,
            iters,
            status,
        )

    # Populate YIELD quote entries
    if np.any(is_yield):
        for i in range(n):
            if not is_yield[i]:
                continue
            start, end = int(batch.offsets[i]), int(batch.offsets[i + 1])
            if start >= end:
                status[i] = STATUS_MATURED
                x_arr[i] = math.nan
                continue
            xi = float(batch.guess_x[i])
            if not math.isfinite(xi):
                status[i] = STATUS_FAILED
                x_arr[i] = math.nan
                continue
            if abs(xi) > cfg.x_abs_max:
                status[i] = STATUS_FAILED
                x_arr[i] = math.nan
                continue
            # Check tau == 0
            if np.all(batch.tau[start:end] == 0.0):
                status[i] = STATUS_YIELD_UNDEFINED
                x_arr[i] = math.nan
            else:
                status[i] = STATUS_QUOTED
                x_arr[i] = xi

    # Compute dirty price and risk in one batch call
    risk_batch_kernel(
        batch.offsets,
        batch.log_cf,
        batch.tau,
        x_arr,
        freq,
        dirty,
        mac,
        mod,
        conv,
        dv01,
    )

    # Preserve exact quote targets for CLEAN/DIRTY/Z_SPREAD and clean = dirty - accrued
    for i in range(n):
        st = status[i]
        if st == STATUS_MATURED:
            dirty[i] = 0.0
            accrued[i] = 0.0
            clean[i] = 0.0
            ytm[i] = math.nan
            continue
        if st == STATUS_YIELD_UNDEFINED:
            if is_clean[i]:
                clean[i] = qv[i]
                dirty[i] = qv[i] + accrued[i]
            elif is_dirty[i]:
                dirty[i] = qv[i]
                clean[i] = dirty[i] - accrued[i]
            else:
                clean[i] = dirty[i] - accrued[i]
            ytm[i] = math.nan
            continue
        if st == STATUS_CONVERGED_BRENT:
            used_fallback[i] = True
        if is_clean[i] and st != STATUS_FAILED:
            clean[i] = qv[i]
            dirty[i] = qv[i] + accrued[i]
        elif is_dirty[i] and st != STATUS_FAILED:
            dirty[i] = qv[i]
            clean[i] = dirty[i] - accrued[i]
        elif is_zspread[i] and st != STATUS_FAILED:
            dirty[i] = curve_dirty[i]
            clean[i] = dirty[i] - accrued[i]
        elif not math.isnan(dirty[i]):
            clean[i] = dirty[i] - accrued[i]
        else:
            clean[i] = math.nan

        if not math.isnan(x_arr[i]) and st != STATUS_FAILED:
            ytm[i] = qv[i] if is_yield[i] else freq[i] * math.expm1(x_arr[i])

    return FastArrays(
        dirty=dirty,
        clean=clean,
        accrued=accrued,
        ytm=ytm,
        mac_duration=mac,
        mod_duration=mod,
        convexity=conv,
        dv01=dv01,
        iters=iters,
        status=status,
        used_fallback=used_fallback,
    )


_STATUS_TO_ENUM: dict[int, SolverStatus] = {
    int(STATUS_CONVERGED_NEWTON): SolverStatus.CONVERGED_NEWTON,
    int(STATUS_CONVERGED_BRENT): SolverStatus.CONVERGED_BRENT,
    int(STATUS_QUOTED): SolverStatus.QUOTED,
    int(STATUS_YIELD_UNDEFINED): SolverStatus.YIELD_UNDEFINED,
    int(STATUS_MATURED): SolverStatus.MATURED,
    int(STATUS_FAILED): SolverStatus.FAILED,
}


def to_results(
    batch: PackedBatch,
    arrays: FastArrays,
    cfg: EngineConfig,
) -> tuple[PricingResult, ...]:
    """Convert FastArrays into Decimal-gridded PricingResult contracts."""
    results: list[PricingResult] = []
    with pricing_context(cfg.decimal_prec):
        for i, isin in enumerate(batch.isins):
            st_code = int(arrays.status[i])
            st_enum = _STATUS_TO_ENUM.get(st_code, SolverStatus.FAILED)
            if st_enum == SolverStatus.FAILED:
                raise SolverError(
                    f"Fast solver/pricer failed for {isin}",
                    isin=isin,
                    context={"status": str(st_code)},
                )
            if st_enum == SolverStatus.MATURED:
                zero_g = to_grid(Decimal("0"), cfg.output_grid)
                results.append(
                    PricingResult(
                        isin=isin,
                        ytm=None,
                        clean=zero_g,
                        accrued=zero_g,
                        dirty=zero_g,
                        macaulay=None,
                        modified=None,
                        convexity=None,
                        dv01=None,
                        solver=SolverMeta(
                            status=SolverStatus.MATURED,
                            iterations=0,
                            residual=Decimal("0"),
                            used_fallback=False,
                        ),
                        path=PricingPath.FAST,
                    )
                )
                continue

            d_val = float(arrays.dirty[i])
            a_val = float(arrays.accrued[i])
            if not (math.isfinite(d_val) and math.isfinite(a_val)):
                raise SolverError(
                    f"Non-finite price output from fast kernel for {isin}",
                    isin=isin,
                )

            dirty_g = to_grid(Decimal(repr(d_val)), cfg.output_grid)
            accrued_g = to_grid(Decimal(repr(a_val)), cfg.output_grid)
            clean_g = dirty_g - accrued_g

            ytm_dec: Decimal | None = None
            if st_enum != SolverStatus.YIELD_UNDEFINED:
                y_val = float(arrays.ytm[i])
                if not math.isfinite(y_val):
                    raise SolverError(f"Non-finite yield output for {isin}", isin=isin)
                ytm_dec = Decimal(repr(y_val))

            def _opt_dec(arr: NDArray[np.float64]) -> Decimal | None:
                v = float(arr[i])
                if math.isnan(v):
                    return None
                return Decimal(repr(v))

            results.append(
                PricingResult(
                    isin=isin,
                    ytm=ytm_dec,
                    clean=clean_g,
                    accrued=accrued_g,
                    dirty=dirty_g,
                    macaulay=_opt_dec(arrays.mac_duration),
                    modified=_opt_dec(arrays.mod_duration),
                    convexity=_opt_dec(arrays.convexity),
                    dv01=_opt_dec(arrays.dv01),
                    solver=SolverMeta(
                        status=st_enum,
                        iterations=int(arrays.iters[i]),
                        residual=Decimal("0"),
                        used_fallback=bool(arrays.used_fallback[i]),
                    ),
                    path=PricingPath.FAST,
                )
            )
    return tuple(results)
