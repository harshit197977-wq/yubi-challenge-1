"""Numba njit safeguarded Newton-Raphson + Brent YTM solver."""

from __future__ import annotations

import math

from numba import njit
import numpy as np
from numpy.typing import NDArray

from yubi_bond.fast.kernels import logsumexp_moments

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]
I32 = NDArray[np.int32]
I8 = NDArray[np.int8]

_STATUS_NEWTON = 0
_STATUS_BRENT = 1
_STATUS_YIELD_UNDEFINED = 3
_STATUS_MATURED = 4
_STATUS_FAILED = 5


@njit(cache=True, fastmath=False, nogil=True)
def newton_one(
    log_cf: F64,
    t: F64,
    start: int,
    end: int,
    log_target: float,
    x0: float,
    xtol: float,
    ftol: float,
    max_iter: int,
    x_abs_max: float,
) -> tuple[float, int, int]:
    """Safeguarded Newton-Raphson solver for log-yield x = ln(1 + y/f)."""
    x = x0
    if x < -x_abs_max:
        x = -x_abs_max
    elif x > x_abs_max:
        x = x_abs_max

    lo = -x_abs_max
    hi = x_abs_max
    has_lo = False
    has_hi = False
    prev_abs_g = math.inf
    stall_count = 0

    for it in range(max_iter):
        g, mean_t = logsumexp_moments(log_cf, t, start, end, x, log_target)
        if not math.isfinite(g) or not math.isfinite(mean_t):
            return x, it, _STATUS_FAILED

        if g > 0.0:
            if not has_lo or x > lo:
                lo = x
                has_lo = True
        elif g < 0.0:
            if not has_hi or x < hi:
                hi = x
                has_hi = True
        else:
            return x, it, _STATUS_NEWTON

        abs_g = abs(g)
        if abs_g <= ftol:
            return x, it, _STATUS_NEWTON

        if it > 0 and abs_g > 0.5 * prev_abs_g:
            stall_count += 1
        else:
            stall_count = 0
        prev_abs_g = abs_g

        if stall_count >= 3 or mean_t <= 1e-300:
            return x, it, _STATUS_FAILED

        dx = g / mean_t
        if abs(dx) <= xtol * max(1.0, abs(x)):
            x_cand = x + dx
            if x_cand < -x_abs_max:
                x_cand = -x_abs_max
            elif x_cand > x_abs_max:
                x_cand = x_abs_max
            g_cand, _ = logsumexp_moments(log_cf, t, start, end, x_cand, log_target)
            if math.isfinite(g_cand) and abs(g_cand) <= 1e-13:
                return x_cand, it + 1, _STATUS_NEWTON
            return x, it, _STATUS_FAILED

        x_next = x + dx
        if abs(x_next) > x_abs_max:
            return x, it, _STATUS_FAILED
        if has_lo and x_next <= lo:
            return x, it, _STATUS_FAILED
        if has_hi and x_next >= hi:
            return x, it, _STATUS_FAILED

        x = x_next

    return x, max_iter, _STATUS_FAILED


@njit(cache=True, fastmath=False, nogil=True)
def brent_one(
    log_cf: F64,
    t: F64,
    start: int,
    end: int,
    log_target: float,
    x_seed: float,
    xtol: float,
    ftol: float,
    brent_max: int,
    bracket_expand: int,
    x_abs_max: float,
) -> tuple[float, int, int]:
    """Bracket expansion + Brent-Dekker fallback solver for log-yield x."""
    a = x_seed
    if a < -x_abs_max:
        a = -x_abs_max
    elif a > x_abs_max:
        a = x_abs_max

    ga, _ = logsumexp_moments(log_cf, t, start, end, a, log_target)
    if not math.isfinite(ga):
        return math.nan, 0, _STATUS_FAILED
    if abs(ga) <= ftol:
        return a, 0, _STATUS_BRENT

    lo = a
    hi = a
    glo = ga
    ghi = ga
    step = 1.0
    found = False

    for _ in range(bracket_expand):
        if glo > 0.0 and ghi < 0.0:
            found = True
            break
        if glo <= 0.0:
            cand_lo = max(-x_abs_max, a - step)
            gc, _ = logsumexp_moments(log_cf, t, start, end, cand_lo, log_target)
            if math.isfinite(gc):
                lo = cand_lo
                glo = gc
                if glo == 0.0:
                    return lo, 0, _STATUS_BRENT
                if glo > 0.0 and ghi < 0.0:
                    found = True
                    break
        if ghi >= 0.0:
            cand_hi = min(x_abs_max, a + step)
            gc, _ = logsumexp_moments(log_cf, t, start, end, cand_hi, log_target)
            if math.isfinite(gc):
                hi = cand_hi
                ghi = gc
                if ghi == 0.0:
                    return hi, 0, _STATUS_BRENT
                if glo > 0.0 and ghi < 0.0:
                    found = True
                    break
        if lo == -x_abs_max and hi == x_abs_max:
            break
        step *= 2.0

    if not found:
        if glo <= 0.0:
            lo = -x_abs_max
            glo, _ = logsumexp_moments(log_cf, t, start, end, lo, log_target)
        if ghi >= 0.0:
            hi = x_abs_max
            ghi, _ = logsumexp_moments(log_cf, t, start, end, hi, log_target)
        if not (math.isfinite(glo) and math.isfinite(ghi) and glo >= 0.0 and ghi <= 0.0):
            return math.nan, 0, _STATUS_FAILED

    a = lo
    b = hi
    fa = glo
    fb = ghi
    if fa == 0.0:
        return a, 0, _STATUS_BRENT
    if fb == 0.0:
        return b, 0, _STATUS_BRENT

    c = a
    fc = fa
    d = b - a
    e = d
    eps = 2.220446049250313e-16

    for it in range(1, brent_max + 1):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c = a
            fc = fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = 2.0 * eps * abs(b) + 0.5 * xtol * max(1.0, abs(b))
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or abs(fb) <= ftol:
            return b, it, _STATUS_BRENT

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if 2.0 * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a = b
        fa = fb
        if abs(d) > tol1:
            b = b + d
        else:
            b = b + (tol1 if xm >= 0.0 else -tol1)
        fb, _ = logsumexp_moments(log_cf, t, start, end, b, log_target)
        if not math.isfinite(fb):
            return math.nan, it, _STATUS_FAILED

    return math.nan, brent_max, _STATUS_FAILED


@njit(cache=True, fastmath=False, nogil=True)
def solve_batch(
    offsets: I64,
    log_cf: F64,
    t: F64,
    log_target: F64,
    x0: F64,
    xtol: float,
    ftol: float,
    newton_max: int,
    brent_max: int,
    bracket_expand: int,
    x_abs_max: float,
    out_x: F64,
    out_iter: I32,
    out_status: I8,
) -> None:
    """Batch solve log-yield x across CSR-packed bonds with Newton + Brent fallback."""
    n = len(offsets) - 1
    for i in range(n):
        start = offsets[i]
        end = offsets[i + 1]
        if start >= end:
            out_x[i] = math.nan
            out_iter[i] = 0
            out_status[i] = _STATUS_MATURED
            continue

        all_zero_t = True
        for j in range(start, end):
            if t[j] != 0.0:
                all_zero_t = False
                break
        if all_zero_t:
            out_x[i] = math.nan
            out_iter[i] = 0
            out_status[i] = _STATUS_YIELD_UNDEFINED
            continue

        lt = log_target[i]
        if not math.isfinite(lt):
            out_x[i] = math.nan
            out_iter[i] = 0
            out_status[i] = _STATUS_FAILED
            continue

        xr, it_n, st_n = newton_one(
            log_cf,
            t,
            start,
            end,
            lt,
            x0[i],
            xtol,
            ftol,
            newton_max,
            x_abs_max,
        )
        if st_n == _STATUS_NEWTON:
            out_x[i] = xr
            out_iter[i] = it_n
            out_status[i] = _STATUS_NEWTON
            continue

        xb, it_b, st_b = brent_one(
            log_cf,
            t,
            start,
            end,
            lt,
            xr,
            xtol,
            ftol,
            brent_max,
            bracket_expand,
            x_abs_max,
        )
        out_x[i] = xb
        out_iter[i] = it_n + it_b
        out_status[i] = st_b
