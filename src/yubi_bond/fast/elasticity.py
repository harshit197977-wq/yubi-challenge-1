"""Numba njit yield shock-grid and demand-curve evaluation kernels."""

from __future__ import annotations

import math

from numba import njit
import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]
I8 = NDArray[np.int8]


@njit(cache=True, fastmath=False, nogil=True)
def shock_grid_kernel(
    offsets: I64,
    log_cf: F64,
    tau: F64,
    x: F64,
    freq: F64,
    shocks: F64,
    out_price: F64,
    out_dp: F64,
) -> None:
    """Evaluate exact repriced dirty prices and price changes across a grid of yield shocks (in decimal units)."""
    n = len(offsets) - 1
    n_shocks = len(shocks)
    for i in range(n):
        start = offsets[i]
        end = offsets[i + 1]
        if start >= end or math.isnan(x[i]):
            for s_idx in range(n_shocks):
                out_price[i, s_idx] = math.nan
                out_dp[i, s_idx] = math.nan
            continue

        xi = x[i]
        f = freq[i]
        one_plus = math.exp(xi)

        # Base dirty price shifted by m_base
        m_base = -math.inf
        for j in range(start, end):
            term = log_cf[j] - tau[j] * xi
            if term > m_base:
                m_base = term

        for s_idx in range(n_shocks):
            dy = shocks[s_idx]
            ratio = dy / (f * one_plus)
            if ratio <= -1.0:
                out_price[i, s_idx] = math.nan
                out_dp[i, s_idx] = math.nan
                continue
            dx = math.log1p(ratio)
            x_new = xi + dx

            # Reprice using log-sum-exp at x_new
            m_new = -math.inf
            for j in range(start, end):
                term = log_cf[j] - tau[j] * x_new
                if term > m_new:
                    m_new = term

            s_p = 0.0
            c_p = 0.0
            s_dp = 0.0
            c_dp = 0.0
            for j in range(start, end):
                tj = tau[j]
                term_new = log_cf[j] - tj * x_new
                w_new = math.exp(term_new - m_new)
                tp = s_p + w_new
                if abs(s_p) >= abs(w_new):
                    c_p += (s_p - tp) + w_new
                else:
                    c_p += (w_new - tp) + s_p
                s_p = tp

                pv_base_scaled = math.exp(log_cf[j] - tj * xi - m_base)
                dp_term = pv_base_scaled * math.expm1(-tj * dx)
                tdp = s_dp + dp_term
                if abs(s_dp) >= abs(dp_term):
                    c_dp += (s_dp - tdp) + dp_term
                else:
                    c_dp += (dp_term - tdp) + s_dp
                s_dp = tdp

            out_price[i, s_idx] = math.exp(m_new) * (s_p + c_p)
            out_dp[i, s_idx] = math.exp(m_base) * (s_dp + c_dp)


@njit(cache=True, fastmath=False, nogil=True)
def demand_grid_kernel(
    model: I8,
    q0: F64,
    y0: F64,
    beta: F64,
    eta: F64,
    q_max: F64,
    p0: F64,
    y: F64,
    price: F64,
    out_log_q: F64,
) -> None:
    """Compute ln Q_d across bonds using AGENTS.md sign conventions (dQ/dy >= 0)."""
    n = len(model)
    for i in range(n):
        mdl = model[i]
        if q0[i] <= 0.0 or not math.isfinite(y[i]) or not math.isfinite(price[i]):
            out_log_q[i] = math.nan
            continue
        lq0 = math.log(q0[i])
        if mdl == 0:  # LOG_LINEAR: ln Q = ln q0 + beta * (y - y0)
            out_log_q[i] = lq0 + beta[i] * (y[i] - y0[i])
        elif mdl == 1:  # LOGISTIC: Q = q_max / (1 + exp(-beta*(y - ym))), Q(y0)=q0
            qm = q_max[i]
            if qm <= q0[i]:
                out_log_q[i] = math.nan
                continue
            b = beta[i]
            if b == 0.0:
                out_log_q[i] = lq0
                continue
            u = b * (y[i] - y0[i]) - math.log(qm / q0[i] - 1.0)
            lqm = math.log(qm)
            if u > 700.0:
                out_log_q[i] = lqm
            elif u < -700.0:
                out_log_q[i] = lqm + u
            else:
                out_log_q[i] = lqm - math.log1p(math.exp(-u))
        elif mdl == 2:  # CONST_ELAST: Q = q0 * (P / P0)**(-eta), eta >= 0
            if price[i] <= 0.0 or p0[i] <= 0.0:
                out_log_q[i] = math.nan
                continue
            out_log_q[i] = lq0 - eta[i] * math.log(price[i] / p0[i])
        else:
            out_log_q[i] = math.nan
