"""Day-count conventions and period fractions using exact integer/Decimal ratios."""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from fractions import Fraction

from yubi_bond.enums import DayCount
from yubi_bond.exceptions import DayCountError


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def days_30_360(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    eom: bool,
    maturity: date,
) -> int:
    """Compute the 30/360 day numerator for the specified 30/360 convention."""
    _ = (eom, maturity)
    if d1 > d2:
        raise DayCountError(
            "d1 must be <= d2",
            context={"d1": d1.isoformat(), "d2": d2.isoformat(), "convention": str(convention)},
        )
    if d1 == d2:
        return 0

    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day

    if convention == DayCount.THIRTY_360_US:
        if _is_last_day_of_feb(d1) and _is_last_day_of_feb(d2):
            day2 = 30
        if _is_last_day_of_feb(d1):
            day1 = 30
        if day2 == 31 and day1 >= 30:
            day2 = 30
        if day1 == 31:
            day1 = 30
    elif convention == DayCount.THIRTY_360_BOND:
        if day1 == 31:
            day1 = 30
        if day2 == 31 and day1 >= 30:
            day2 = 30
    elif convention == DayCount.THIRTY_E_360:
        if day1 == 31:
            day1 = 30
        if day2 == 31:
            day2 = 30
    else:
        raise DayCountError(
            f"{convention} is not a 30/360 convention",
            context={"convention": str(convention)},
        )

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)


def _quasi_fraction(d1: date, d2: date, quasi: Sequence[tuple[date, date]]) -> Fraction:
    if not quasi:
        raise DayCountError(
            "quasi periods are required for actual-day period fraction",
            context={"d1": d1.isoformat(), "d2": d2.isoformat()},
        )
    total = Fraction(0, 1)
    for q0, q1 in quasi:
        if q1 <= q0:
            raise DayCountError(
                "invalid quasi period with q1 <= q0",
                context={"q0": q0.isoformat(), "q1": q1.isoformat()},
            )
        ov_start = d1 if d1 > q0 else q0
        ov_end = d2 if d2 < q1 else q1
        if ov_end > ov_start:
            total += Fraction((ov_end - ov_start).days, (q1 - q0).days)
    if total == 0 and d1 < d2:
        raise DayCountError(
            "quasi periods do not overlap [d1, d2]",
            context={"d1": d1.isoformat(), "d2": d2.isoformat()},
        )
    return total


def _act_act_isda_fraction(d1: date, d2: date) -> Fraction:
    days_nonleap = 0
    days_leap = 0
    for year in range(d1.year, d2.year + 1):
        y_start = date(year, 1, 1)
        y_end = date(year + 1, 1, 1)
        seg_start = d1 if d1 > y_start else y_start
        seg_end = d2 if d2 < y_end else y_end
        if seg_end > seg_start:
            span = (seg_end - seg_start).days
            if calendar.isleap(year):
                days_leap += span
            else:
                days_nonleap += span
    return Fraction(days_nonleap, 365) + Fraction(days_leap, 366)


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    freq: int,
    quasi: Sequence[tuple[date, date]],
    eom: bool,
    maturity: date,
) -> Decimal:
    """Compute accrual year fraction alpha(d1, d2) under the active Decimal context."""
    if not isinstance(convention, DayCount):
        try:
            convention = DayCount(convention)
        except ValueError:
            raise DayCountError(
                f"Unsupported day-count convention: {convention!r}",
                context={"convention": str(convention)},
            ) from None

    if d1 > d2:
        raise DayCountError(
            "d1 must be <= d2",
            context={"d1": d1.isoformat(), "d2": d2.isoformat(), "convention": str(convention)},
        )
    if d1 == d2:
        return Decimal("0")

    eff_freq = freq if freq > 0 else 1

    if convention == DayCount.ACT_360:
        return Decimal((d2 - d1).days) / Decimal(360)
    if convention == DayCount.ACT_365F:
        return Decimal((d2 - d1).days) / Decimal(365)
    if convention == DayCount.ACT_ACT_ISDA:
        frac = _act_act_isda_fraction(d1, d2)
        return Decimal(frac.numerator) / Decimal(frac.denominator)
    if convention == DayCount.ACT_ACT_ICMA:
        if len(quasi) == 1:
            q0, q1 = quasi[0]
            if q1 <= q0:
                raise DayCountError(
                    "invalid quasi period with q1 <= q0",
                    context={"q0": q0.isoformat(), "q1": q1.isoformat()},
                )
            if d1 == q0 and d2 == q1:
                return Decimal("1") / Decimal(eff_freq)
            ov_start = d1 if d1 > q0 else q0
            ov_end = d2 if d2 < q1 else q1
            if ov_end > ov_start:
                return Decimal((ov_end - ov_start).days) / Decimal((q1 - q0).days * eff_freq)
            raise DayCountError(
                "quasi periods do not overlap [d1, d2]",
                context={"d1": d1.isoformat(), "d2": d2.isoformat()},
            )
        frac = _quasi_fraction(d1, d2, quasi)
        return Decimal(frac.numerator) / Decimal(frac.denominator * eff_freq)
    if convention in (DayCount.THIRTY_360_BOND, DayCount.THIRTY_E_360, DayCount.THIRTY_360_US):
        days = days_30_360(d1, d2, convention, eom=eom, maturity=maturity)
        return Decimal(days) / Decimal(360)

    raise DayCountError(
        f"Unsupported day-count convention: {convention}",
        context={"convention": str(convention)},
    )


def period_fraction(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    freq: int,
    quasi: Sequence[tuple[date, date]],
    eom: bool,
    maturity: date,
) -> Decimal:
    """Compute discounting period fraction pf(d1, d2) under the active Decimal context."""
    if not isinstance(convention, DayCount):
        try:
            convention = DayCount(convention)
        except ValueError:
            raise DayCountError(
                f"Unsupported day-count convention: {convention!r}",
                context={"convention": str(convention)},
            ) from None

    if d1 > d2:
        raise DayCountError(
            "d1 must be <= d2",
            context={"d1": d1.isoformat(), "d2": d2.isoformat(), "convention": str(convention)},
        )
    if d1 == d2:
        return Decimal("0")

    eff_freq = freq if freq > 0 else 1

    if convention in (DayCount.THIRTY_360_BOND, DayCount.THIRTY_E_360, DayCount.THIRTY_360_US):
        days = days_30_360(d1, d2, convention, eom=eom, maturity=maturity)
        return Decimal(days * eff_freq) / Decimal(360)

    if len(quasi) == 1:
        q0, q1 = quasi[0]
        if q1 <= q0:
            raise DayCountError(
                "invalid quasi period with q1 <= q0",
                context={"q0": q0.isoformat(), "q1": q1.isoformat()},
            )
        if d1 == q0 and d2 == q1:
            return Decimal("1")
        ov_start = d1 if d1 > q0 else q0
        ov_end = d2 if d2 < q1 else q1
        if ov_end > ov_start:
            return Decimal((ov_end - ov_start).days) / Decimal((q1 - q0).days)
        raise DayCountError(
            "quasi periods do not overlap [d1, d2]",
            context={"d1": d1.isoformat(), "d2": d2.isoformat()},
        )

    frac = _quasi_fraction(d1, d2, quasi)
    return Decimal(frac.numerator) / Decimal(frac.denominator)
