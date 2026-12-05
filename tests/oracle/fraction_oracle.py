"""Independent pure-Fraction rational oracle (shares zero code with src/yubi_bond/ref)."""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction


def _is_feb_last(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def oracle_days_30_360(d1: date, d2: date, convention: str) -> int:
    if d1 == d2:
        return 0
    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day
    if convention == "30/360 US":
        if _is_feb_last(d1) and _is_feb_last(d2):
            day2 = 30
        if _is_feb_last(d1):
            day1 = 30
        if day2 == 31 and day1 >= 30:
            day2 = 30
        if day1 == 31:
            day1 = 30
    elif convention == "30/360 BOND":
        if day1 == 31:
            day1 = 30
        if day2 == 31 and day1 >= 30:
            day2 = 30
    elif convention == "30E/360":
        if day1 == 31:
            day1 = 30
        if day2 == 31:
            day2 = 30
    else:
        raise ValueError(f"Unknown 30/360 convention: {convention}")
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)


def oracle_year_fraction(
    d1: date,
    d2: date,
    convention: str,
    *,
    freq: int = 2,
    quasi: Sequence[tuple[date, date]] = (),
) -> Fraction:
    if d1 == d2:
        return Fraction(0, 1)
    if convention == "ACT/360":
        return Fraction((d2 - d1).days, 360)
    if convention == "ACT/365F":
        return Fraction((d2 - d1).days, 365)
    if convention == "ACT/ACT ISDA":
        total = Fraction(0, 1)
        for yr in range(d1.year, d2.year + 1):
            a = max(d1, date(yr, 1, 1))
            b = min(d2, date(yr + 1, 1, 1))
            if b > a:
                denom = 366 if calendar.isleap(yr) else 365
                total += Fraction((b - a).days, denom)
        return total
    if convention == "ACT/ACT ICMA":
        return oracle_period_fraction(d1, d2, convention, freq=freq, quasi=quasi) / freq
    if convention in ("30/360 US", "30/360 BOND", "30E/360"):
        return Fraction(oracle_days_30_360(d1, d2, convention), 360)
    raise ValueError(f"Unknown convention: {convention}")


def oracle_period_fraction(
    d1: date,
    d2: date,
    convention: str,
    *,
    freq: int = 2,
    quasi: Sequence[tuple[date, date]] = (),
) -> Fraction:
    if d1 == d2:
        return Fraction(0, 1)
    if convention in ("30/360 US", "30/360 BOND", "30E/360"):
        return Fraction(oracle_days_30_360(d1, d2, convention) * freq, 360)
    total = Fraction(0, 1)
    for q0, q1 in quasi:
        a = max(d1, q0)
        b = min(d2, q1)
        if b > a:
            total += Fraction((b - a).days, (q1 - q0).days)
    return total


def _round_frac(val: Fraction, scale: int = 10**40) -> Fraction:
    num = val.numerator * scale
    den = val.denominator
    q, rem = divmod(num, den)
    twice_rem = 2 * rem
    if twice_rem > den or (twice_rem == den and (q & 1) == 1):
        q += 1
    return Fraction(q, scale)


def _ln_series(x: Fraction, terms: int = 40) -> Fraction:
    """Compute ln(x) for x > 0 via range reduction and atanh series in pure Fraction."""
    k = 0
    cur = x
    four_thirds = Fraction(4, 3)
    two_thirds = Fraction(2, 3)
    while cur > four_thirds:
        cur /= 2
        k += 1
    while cur < two_thirds:
        cur *= 2
        k -= 1
    t = (cur - 1) / (cur + 1)
    t2 = t * t
    power = t
    s = Fraction(0, 1)
    for n in range(terms):
        s += power / (2 * n + 1)
        power = _round_frac(power * t2)
    ln_cur = 2 * s
    if k != 0:
        t_ln2 = Fraction(1, 3)
        t2_ln2 = Fraction(1, 9)
        p_ln2 = t_ln2
        s_ln2 = Fraction(0, 1)
        for n in range(55):
            s_ln2 += p_ln2 / (2 * n + 1)
            p_ln2 = _round_frac(p_ln2 * t2_ln2)
        ln2 = 2 * s_ln2
        ln_cur += k * ln2
    return _round_frac(ln_cur)


def _exp_series(u: Fraction, terms: int = 45) -> Fraction:
    """Compute exp(u) in pure Fraction via k*ln(2) reduction."""
    if u == 0:
        return Fraction(1, 1)
    t_ln2 = Fraction(1, 3)
    t2_ln2 = Fraction(1, 9)
    p_ln2 = t_ln2
    s_ln2 = Fraction(0, 1)
    for n in range(55):
        s_ln2 += p_ln2 / (2 * n + 1)
        p_ln2 = _round_frac(p_ln2 * t2_ln2)
    ln2 = 2 * s_ln2

    k = int(round(float(u / ln2)))
    r = u - k * ln2
    term = Fraction(1, 1)
    s = Fraction(1, 1)
    for n in range(1, terms + 1):
        term = _round_frac(term * r / n)
        s += term
    if k >= 0:
        return _round_frac(s * (2**k))
    return _round_frac(s / (2 ** (-k)))


def oracle_pow(base: Fraction, exp_frac: Fraction) -> Fraction:
    """Compute base**exp_frac exactly for integers, or to 1e-40 in pure Fraction."""
    if exp_frac == 0:
        return Fraction(1, 1)
    if exp_frac.denominator == 1:
        n = exp_frac.numerator
        return base**n if n >= 0 else Fraction(1, 1) / (base ** (-n))
    return _exp_series(exp_frac * _ln_series(base))


def oracle_dirty_price(
    cashflows: Sequence[Fraction],
    taus: Sequence[Fraction],
    y: Fraction,
    freq: int,
) -> Fraction:
    """Compute dirty price per 100 notional in pure Fraction arithmetic."""
    base = Fraction(1, 1) + y / freq
    total = Fraction(0, 1)
    for cf, tau in zip(cashflows, taus):
        total += cf * oracle_pow(base, -tau)
    return total


def oracle_annuity_price(
    coupon_rate: Fraction,
    y: Fraction,
    freq: int,
    n_periods: int,
    redemption: Fraction = Fraction(100, 1),
) -> Fraction:
    """Closed-form exact rational price for a regular-period fixed bond on a coupon date."""
    if y == 0:
        return coupon_rate * n_periods / freq * 100 + redemption
    r = y / freq
    v = Fraction(1, 1) / (Fraction(1, 1) + r)
    vn = v**n_periods
    return 100 * (coupon_rate / y) * (Fraction(1, 1) - vn) + redemption * vn


def oracle_level_annuity_bond_price(
    pmt_per_100: Fraction,
    y: Fraction,
    freq: int,
    n_periods: int,
) -> Fraction:
    """Closed-form exact rational PV of n_periods equal cash flows pmt_per_100."""
    if y == 0:
        return pmt_per_100 * n_periods
    r = y / freq
    v = Fraction(1, 1) / (Fraction(1, 1) + r)
    return pmt_per_100 * (Fraction(1, 1) - v**n_periods) / r


def fraction_to_grid(val: Fraction, digits: int = 16) -> Decimal:
    """Convert a Fraction directly to Decimal quantized to 10^-digits (ROUND_HALF_EVEN)."""
    scale = 10**digits
    num = val.numerator * scale
    den = val.denominator
    sign = -1 if num < 0 else 1
    num = abs(num)
    q, rem = divmod(num, den)
    twice_rem = 2 * rem
    if twice_rem > den or (twice_rem == den and (q & 1) == 1):
        q += 1
    signed_q = sign * q
    return (Decimal(signed_q) / Decimal(scale)).quantize(
        Decimal(f"1E-{digits}"), rounding=ROUND_HALF_EVEN
    )
