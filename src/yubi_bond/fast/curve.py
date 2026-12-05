"""Numba njit zero-curve interpolation and curve-based batch pricing."""

from __future__ import annotations

import math

from numba import njit
import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


@njit(cache=True, fastmath=False, nogil=True)
def interp_log_df(
    t: F64,
    pillar_t: F64,
    pillar_val: F64,
    mode: int,
    out: F64,
) -> None:
    """Interpolate ln(DF) for times t. mode=0: LOG_LINEAR_DF (pillar_val=ln_df), mode=1: LINEAR_ZERO (pillar_val=z)."""
    k = len(pillar_t)
    m = len(t)
    for i in range(m):
        ti = t[i]
        if ti <= 0.0:
            out[i] = 0.0
            continue
        if ti <= pillar_t[0]:
            z0 = -pillar_val[0] / pillar_t[0] if mode == 0 else pillar_val[0]
            out[i] = -z0 * ti
            continue
        if ti >= pillar_t[k - 1]:
            zn = -pillar_val[k - 1] / pillar_t[k - 1] if mode == 0 else pillar_val[k - 1]
            out[i] = -zn * ti
            continue

        # Binary search for idx such that pillar_t[idx] <= ti <= pillar_t[idx + 1]
        lo = 0
        hi = k - 1
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if pillar_t[mid] <= ti:
                lo = mid
            else:
                hi = mid

        t0 = pillar_t[lo]
        t1 = pillar_t[lo + 1]
        v0 = pillar_val[lo]
        v1 = pillar_val[lo + 1]
        frac = (ti - t0) / (t1 - t0)
        val = v0 + (v1 - v0) * frac
        if mode == 0:
            out[i] = val
        else:
            out[i] = -val * ti


@njit(cache=True, fastmath=False, nogil=True)
def curve_price_batch(
    offsets: I64,
    log_cf: F64,
    t_curve: F64,
    log_df: F64,
    z: F64,
    out_dirty: F64,
) -> None:
    """Batch price CSR-packed bonds from interpolated log_df and flat z-spreads."""
    n = len(offsets) - 1
    for i in range(n):
        start = offsets[i]
        end = offsets[i + 1]
        if start >= end:
            out_dirty[i] = 0.0
            continue
        zi = z[i]
        m = -math.inf
        for j in range(start, end):
            term = log_cf[j] + log_df[j] - zi * t_curve[j]
            if term > m:
                m = term
        if not math.isfinite(m):
            out_dirty[i] = math.nan
            continue
        s = 0.0
        c = 0.0
        for j in range(start, end):
            term = log_cf[j] + log_df[j] - zi * t_curve[j]
            w = math.exp(term - m)
            t_sum = s + w
            if abs(s) >= abs(w):
                c += (s - t_sum) + w
            else:
                c += (w - t_sum) + s
            s = t_sum
        out_dirty[i] = math.exp(m) * (s + c)
