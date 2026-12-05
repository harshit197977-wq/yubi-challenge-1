"""Numba njit batch pricing and risk kernels with log-sum-exp and Neumaier summation."""

from __future__ import annotations

import math

from numba import njit
import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


@njit(cache=True, fastmath=False, nogil=True)
def logsumexp_moments(
    log_cf: F64,
    t: F64,
    start: int,
    end: int,
    x: float,
    log_target: float,
) -> tuple[float, float]:
    """Compute g(x) = ln(sum exp(log_cf_i - log_target - t_i*x)) and PV-weighted mean_t."""
    if start >= end:
        return math.nan, math.nan

    m = -math.inf
    for i in range(start, end):
        term = log_cf[i] - log_target - t[i] * x
        if term > m:
            m = term

    if not math.isfinite(m):
        return math.nan, math.nan

    s = 0.0
    cs = 0.0
    st = 0.0
    cst = 0.0
    for i in range(start, end):
        term = log_cf[i] - log_target - t[i] * x
        w = math.exp(term - m)
        # Neumaier sum for w
        ts = s + w
        if abs(s) >= abs(w):
            cs += (s - ts) + w
        else:
            cs += (w - ts) + s
        s = ts

        wt = w * t[i]
        tt = st + wt
        if abs(st) >= abs(wt):
            cst += (st - tt) + wt
        else:
            cst += (wt - tt) + st
        st = tt

    total_s = s + cs
    total_st = st + cst
    if total_s <= 0.0 or not math.isfinite(total_s):
        return math.nan, math.nan

    g = m + math.log(total_s)
    mean_t = total_st / total_s
    return g, mean_t


@njit(cache=True, fastmath=False, nogil=True)
def price_one(
    log_cf: F64,
    t: F64,
    start: int,
    end: int,
    x: float,
) -> float:
    """Compute dirty price per 100 notional using shifted Neumaier summation."""
    if start >= end:
        return 0.0

    m = -math.inf
    for i in range(start, end):
        term = log_cf[i] - t[i] * x
        if term > m:
            m = term

    if not math.isfinite(m):
        return math.nan

    s = 0.0
    c = 0.0
    for i in range(start, end):
        term = log_cf[i] - t[i] * x
        w = math.exp(term - m)
        t_sum = s + w
        if abs(s) >= abs(w):
            c += (s - t_sum) + w
        else:
            c += (w - t_sum) + s
        s = t_sum

    return math.exp(m) * (s + c)


@njit(cache=True, fastmath=False, nogil=True)
def price_batch_kernel(
    offsets: I64,
    log_cf: F64,
    tau: F64,
    x: F64,
    out_dirty: F64,
) -> None:
    """Batch compute dirty prices for CSR-packed bonds."""
    n = len(offsets) - 1
    for i in range(n):
        start = offsets[i]
        end = offsets[i + 1]
        if start >= end:
            out_dirty[i] = 0.0
        elif math.isnan(x[i]):
            # tau == 0 case uses undiscounted sum (x = 0.0) if active flows exist
            out_dirty[i] = price_one(log_cf, tau, start, end, 0.0)
        else:
            out_dirty[i] = price_one(log_cf, tau, start, end, x[i])


@njit(cache=True, fastmath=False, nogil=True)
def risk_batch_kernel(
    offsets: I64,
    log_cf: F64,
    tau: F64,
    x: F64,
    freq: F64,
    out_dirty: F64,
    out_mac: F64,
    out_mod: F64,
    out_conv: F64,
    out_dv01: F64,
) -> None:
    """Batch compute dirty price, Macaulay/modified duration, convexity, and DV01."""
    n = len(offsets) - 1
    for i in range(n):
        start = offsets[i]
        end = offsets[i + 1]
        if start >= end:
            out_dirty[i] = 0.0
            out_mac[i] = math.nan
            out_mod[i] = math.nan
            out_conv[i] = math.nan
            out_dv01[i] = math.nan
            continue

        all_zero_tau = True
        for j in range(start, end):
            if tau[j] != 0.0:
                all_zero_tau = False
                break

        if all_zero_tau:
            out_dirty[i] = price_one(log_cf, tau, start, end, 0.0)
            out_mac[i] = 0.0
            out_mod[i] = 0.0
            out_conv[i] = 0.0
            out_dv01[i] = 0.0
            continue

        xi = x[i]
        if math.isnan(xi):
            out_dirty[i] = math.nan
            out_mac[i] = math.nan
            out_mod[i] = math.nan
            out_conv[i] = math.nan
            out_dv01[i] = math.nan
            continue

        m = -math.inf
        for j in range(start, end):
            term = log_cf[j] - tau[j] * xi
            if term > m:
                m = term

        s0 = 0.0
        c0 = 0.0
        s1 = 0.0
        c1 = 0.0
        s2 = 0.0
        c2 = 0.0
        for j in range(start, end):
            tj = tau[j]
            w = math.exp(log_cf[j] - tj * xi - m)

            t0 = s0 + w
            if abs(s0) >= abs(w):
                c0 += (s0 - t0) + w
            else:
                c0 += (w - t0) + s0
            s0 = t0

            wt1 = w * tj
            t1 = s1 + wt1
            if abs(s1) >= abs(wt1):
                c1 += (s1 - t1) + wt1
            else:
                c1 += (wt1 - t1) + s1
            s1 = t1

            wt2 = wt1 * (tj + 1.0)
            t2 = s2 + wt2
            if abs(s2) >= abs(wt2):
                c2 += (s2 - t2) + wt2
            else:
                c2 += (wt2 - t2) + s2
            s2 = t2

        sum0 = s0 + c0
        sum1 = s1 + c1
        sum2 = s2 + c2
        dirty = math.exp(m) * sum0
        out_dirty[i] = dirty

        if sum0 <= 0.0 or not math.isfinite(dirty):
            out_mac[i] = math.nan
            out_mod[i] = math.nan
            out_conv[i] = math.nan
            out_dv01[i] = math.nan
            continue

        f = freq[i]
        one_plus = math.exp(xi)
        d_mac = (sum1 / sum0) / f
        d_mod = d_mac / one_plus
        conv = (sum2 / sum0) / (f * f * one_plus * one_plus)
        dv01 = d_mod * dirty * 1e-4

        out_mac[i] = d_mac
        out_mod[i] = d_mod
        out_conv[i] = conv
        out_dv01[i] = dv01
