"""Decimal-to-CSR float64 array packing and deterministic batch replication."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import math

import numpy as np
from numpy.typing import NDArray

from yubi_bond.cashflows import SettlementView
from yubi_bond.contracts.market import BondQuote
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.curves import DiscountCurve
from yubi_bond.enums import Interpolation, QuoteBasis
from yubi_bond.ref.decimal_ctx import pricing_context

STATUS_CONVERGED_NEWTON = np.int8(0)
STATUS_CONVERGED_BRENT = np.int8(1)
STATUS_QUOTED = np.int8(2)
STATUS_YIELD_UNDEFINED = np.int8(3)
STATUS_MATURED = np.int8(4)
STATUS_FAILED = np.int8(5)

QB_CLEAN = np.int8(0)
QB_DIRTY = np.int8(1)
QB_YIELD = np.int8(2)
QB_Z_SPREAD = np.int8(3)

_QUOTE_BASIS_MAP: dict[QuoteBasis, np.int8] = {
    QuoteBasis.CLEAN: QB_CLEAN,
    QuoteBasis.DIRTY: QB_DIRTY,
    QuoteBasis.YIELD: QB_YIELD,
    QuoteBasis.Z_SPREAD: QB_Z_SPREAD,
}


@dataclass(frozen=True, slots=True)
class PackedBatch:
    offsets: NDArray[np.int64]
    tau: NDArray[np.float64]
    log_cf: NDArray[np.float64]
    t_curve: NDArray[np.float64]
    log_df: NDArray[np.float64]
    freq: NDArray[np.float64]
    accrued: NDArray[np.float64]
    quote_basis: NDArray[np.int8]
    quote_value: NDArray[np.float64]
    guess_x: NDArray[np.float64]
    isins: tuple[str, ...]


def pack(
    views: Sequence[SettlementView],
    terms: Sequence[BondTermSheet],
    quotes: Sequence[BondQuote],
    curve: DiscountCurve,
    value_date: date,
) -> PackedBatch:
    """Pack Decimal settlement views, quotes, and curve data into C-contiguous CSR arrays."""
    n = len(views)
    if len(terms) != n or len(quotes) != n:
        raise ValueError("views, terms, and quotes must have equal length")

    offsets_list: list[int] = [0]
    tau_list: list[float] = []
    log_cf_list: list[float] = []
    t_curve_list: list[float] = []

    freq_arr = np.empty(n, dtype=np.float64)
    accrued_arr = np.empty(n, dtype=np.float64)
    qb_arr = np.empty(n, dtype=np.int8)
    qv_arr = np.empty(n, dtype=np.float64)
    guess_arr = np.empty(n, dtype=np.float64)
    isins: list[str] = []

    with pricing_context(50):
        for i, (view, ts, quote) in enumerate(zip(views, terms, quotes)):
            isins.append(ts.isin)
            eff_freq = ts.freq if ts.freq > 0 else 1
            freq_arr[i] = float(eff_freq)
            accrued_arr[i] = float(view.accrued)
            qb_arr[i] = _QUOTE_BASIS_MAP[quote.basis]
            qv_arr[i] = float(quote.value)

            if view.flows:
                n_s = view.flows[0].notional_outstanding
                scale = Decimal("100") / n_s
                if quote.basis == QuoteBasis.YIELD:
                    one_plus_y = Decimal("1") + quote.value / Decimal(eff_freq)
                    guess_arr[i] = float(one_plus_y.ln()) if one_plus_y > 0 else math.nan
                else:
                    c_guess = view.flows[0].rate
                    one_plus = float(Decimal("1") + c_guess / Decimal(eff_freq))
                    guess_arr[i] = math.log(one_plus) if one_plus > 0.0 else 0.0

                for cf, tau_i in zip(view.flows, view.tau):
                    if cf.total > 0:
                        cf_100 = cf.total * scale
                        tau_list.append(float(tau_i))
                        if cf_100 < Decimal("1E300"):
                            log_cf_list.append(math.log(float(cf_100)))
                        else:
                            log_cf_list.append(float(cf_100.ln()))
                        t_c = max(0, (cf.pay_date_adj - value_date).days) / 365.0
                        t_curve_list.append(t_c)
            else:
                guess_arr[i] = 0.0

            offsets_list.append(len(tau_list))

    offsets = np.ascontiguousarray(offsets_list, dtype=np.int64)
    tau = np.ascontiguousarray(tau_list, dtype=np.float64)
    log_cf = np.ascontiguousarray(log_cf_list, dtype=np.float64)
    t_curve = np.ascontiguousarray(t_curve_list, dtype=np.float64)
    log_df = np.empty(len(t_curve_list), dtype=np.float64)

    if len(t_curve_list) > 0:
        from yubi_bond.fast.curve import interp_log_df

        pillar_t, pillar_val = curve.pillars_float()
        mode = 0 if curve.spec.interpolation == Interpolation.LOG_LINEAR_DF else 1
        interp_log_df(t_curve, pillar_t, pillar_val, mode, log_df)

    return PackedBatch(
        offsets=offsets,
        tau=tau,
        log_cf=log_cf,
        t_curve=t_curve,
        log_df=log_df,
        freq=np.ascontiguousarray(freq_arr, dtype=np.float64),
        accrued=np.ascontiguousarray(accrued_arr, dtype=np.float64),
        quote_basis=np.ascontiguousarray(qb_arr, dtype=np.int8),
        quote_value=np.ascontiguousarray(qv_arr, dtype=np.float64),
        guess_x=np.ascontiguousarray(guess_arr, dtype=np.float64),
        isins=tuple(isins),
    )


def replicate(batch: PackedBatch, n_target: int) -> PackedBatch:
    """Replicate or slice a PackedBatch deterministically to n_target bonds."""
    if n_target < 0:
        raise ValueError("n_target must be non-negative")
    n_src = len(batch.isins)
    if n_target == 0 or n_src == 0:
        return PackedBatch(
            offsets=np.zeros(n_target + 1, dtype=np.int64),
            tau=np.empty(0, dtype=np.float64),
            log_cf=np.empty(0, dtype=np.float64),
            t_curve=np.empty(0, dtype=np.float64),
            log_df=np.empty(0, dtype=np.float64),
            freq=np.empty(n_target, dtype=np.float64),
            accrued=np.empty(n_target, dtype=np.float64),
            quote_basis=np.empty(n_target, dtype=np.int8),
            quote_value=np.empty(n_target, dtype=np.float64),
            guess_x=np.empty(n_target, dtype=np.float64),
            isins=(),
        )
    if n_target == n_src:
        return batch

    full_reps, rem = divmod(n_target, n_src)
    m_src = len(batch.tau)
    rem_m = int(batch.offsets[rem])
    m_total = full_reps * m_src + rem_m

    offsets = np.empty(n_target + 1, dtype=np.int64)
    offsets[0] = 0
    bond_lengths = np.diff(batch.offsets)
    rep_lengths = np.empty(n_target, dtype=np.int64)
    idx = 0
    for _ in range(full_reps):
        rep_lengths[idx : idx + n_src] = bond_lengths
        idx += n_src
    if rem > 0:
        rep_lengths[idx:] = bond_lengths[:rem]
    np.cumsum(rep_lengths, out=offsets[1:])

    def _tile_edge(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.empty(m_total, dtype=np.float64)
        pos = 0
        for _ in range(full_reps):
            out[pos : pos + m_src] = arr
            pos += m_src
        if rem_m > 0:
            out[pos:] = arr[:rem_m]
        return out

    def _tile_bond_f64(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.empty(n_target, dtype=np.float64)
        pos = 0
        for _ in range(full_reps):
            out[pos : pos + n_src] = arr
            pos += n_src
        if rem > 0:
            out[pos:] = arr[:rem]
        return out

    def _tile_bond_i8(arr: NDArray[np.int8]) -> NDArray[np.int8]:
        out = np.empty(n_target, dtype=np.int8)
        pos = 0
        for _ in range(full_reps):
            out[pos : pos + n_src] = arr
            pos += n_src
        if rem > 0:
            out[pos:] = arr[:rem]
        return out

    isins_out = batch.isins * full_reps + batch.isins[:rem]

    return PackedBatch(
        offsets=offsets,
        tau=_tile_edge(batch.tau),
        log_cf=_tile_edge(batch.log_cf),
        t_curve=_tile_edge(batch.t_curve),
        log_df=_tile_edge(batch.log_df),
        freq=_tile_bond_f64(batch.freq),
        accrued=_tile_bond_f64(batch.accrued),
        quote_basis=_tile_bond_i8(batch.quote_basis),
        quote_value=_tile_bond_f64(batch.quote_value),
        guess_x=_tile_bond_f64(batch.guess_x),
        isins=isins_out,
    )
