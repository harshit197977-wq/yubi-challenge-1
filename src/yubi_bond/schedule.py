"""Index-anchored coupon schedule and quasi-coupon period generation."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

from yubi_bond.calendars import Calendar
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.enums import StubType
from yubi_bond.exceptions import ScheduleError


def add_months(anchor: date, months: int, *, eom: bool) -> date:
    """Add signed months from a fixed anchor date without 31->28 drift."""
    total_months = anchor.year * 12 + (anchor.month - 1) + months
    year, month0 = divmod(total_months, 12)
    month = month0 + 1
    dim = calendar.monthrange(year, month)[1]
    is_anchor_eom = anchor.day == calendar.monthrange(anchor.year, anchor.month)[1]
    day = dim if (eom and is_anchor_eom) else min(anchor.day, dim)
    return date(year, month, day)


@dataclass(frozen=True, slots=True)
class Period:
    accrual_start: date
    accrual_end: date
    payment_date: date
    ex_date: date | None
    quasi: tuple[tuple[date, date], ...]
    is_stub: bool


def _build_backward_periods(
    ts: BondTermSheet,
    step_months: int,
    *,
    max_periods: int,
) -> list[tuple[date, date, tuple[tuple[date, date], ...], bool]]:
    grid: list[date] = [ts.maturity]
    k = 1
    while True:
        d = add_months(ts.maturity, -k * step_months, eom=ts.eom)
        grid.append(d)
        if d <= ts.issue:
            break
        if len(grid) > max_periods + 4:
            raise ScheduleError(
                "Schedule exceeds max_periods",
                isin=ts.isin,
                context={"max_periods": str(max_periods)},
            )
        k += 1

    # grid is descending: [maturity, U_1, ..., U_K, U_{K+1}] with U_{K+1} <= issue < U_K
    u_last = grid[-1]
    reg_desc = grid[:-1]  # U_0 (maturity) down to U_K (> issue)

    if u_last == ts.issue:
        if ts.stub in (StubType.SHORT_FIRST, StubType.LONG_FIRST):
            raise ScheduleError(
                f"Declared stub {ts.stub} is incompatible with regular grid dates",
                isin=ts.isin,
                context={"stub": str(ts.stub), "issue": ts.issue.isoformat()},
            )
        boundaries = list(reversed(reg_desc)) + []
        boundaries = [ts.issue] + list(reversed(reg_desc))
        periods: list[tuple[date, date, tuple[tuple[date, date], ...], bool]] = []
        for i in range(len(boundaries) - 1):
            a, b = boundaries[i], boundaries[i + 1]
            periods.append((a, b, ((a, b),), False))
        return periods

    # u_last < ts.issue => there is a first stub
    if ts.stub == StubType.NONE:
        raise ScheduleError(
            "Issue and maturity dates do not align without a stub, but stub=NONE",
            isin=ts.isin,
            context={"stub": str(ts.stub), "issue": ts.issue.isoformat()},
        )

    reg_asc = list(reversed(reg_desc))  # [U_K, ..., maturity]
    if ts.stub == StubType.SHORT_FIRST:
        u_k = reg_asc[0]
        periods = [(ts.issue, u_k, ((u_last, u_k),), True)]
        for i in range(len(reg_asc) - 1):
            a, b = reg_asc[i], reg_asc[i + 1]
            periods.append((a, b, ((a, b),), False))
        return periods

    if ts.stub == StubType.LONG_FIRST:
        if len(reg_asc) < 2:
            raise ScheduleError(
                "Cannot construct LONG_FIRST stub with fewer than two future grid dates",
                isin=ts.isin,
                context={"stub": str(ts.stub)},
            )
        u_k = reg_asc[0]
        u_k_minus_1 = reg_asc[1]
        periods = [(ts.issue, u_k_minus_1, ((u_last, u_k), (u_k, u_k_minus_1)), True)]
        for i in range(1, len(reg_asc) - 1):
            a, b = reg_asc[i], reg_asc[i + 1]
            periods.append((a, b, ((a, b),), False))
        return periods

    raise ScheduleError(
        f"Unexpected stub type in backward schedule: {ts.stub}",
        isin=ts.isin,
        context={"stub": str(ts.stub)},
    )


def _build_forward_periods(
    ts: BondTermSheet,
    step_months: int,
    *,
    max_periods: int,
) -> list[tuple[date, date, tuple[tuple[date, date], ...], bool]]:
    grid: list[date] = [ts.issue]
    k = 1
    while True:
        d = add_months(ts.issue, k * step_months, eom=ts.eom)
        grid.append(d)
        if d >= ts.maturity:
            break
        if len(grid) > max_periods + 4:
            raise ScheduleError(
                "Schedule exceeds max_periods",
                isin=ts.isin,
                context={"max_periods": str(max_periods)},
            )
        k += 1

    # grid is ascending: [issue, U_1, ..., U_K, U_{K+1}] with U_K < maturity <= U_{K+1}
    u_next = grid[-1]
    reg_asc = grid[:-1]  # [issue, ..., U_K]

    if u_next == ts.maturity:
        raise ScheduleError(
            f"Declared stub {ts.stub} is incompatible with regular grid dates",
            isin=ts.isin,
            context={"stub": str(ts.stub), "maturity": ts.maturity.isoformat()},
        )

    if ts.stub == StubType.SHORT_LAST:
        periods: list[tuple[date, date, tuple[tuple[date, date], ...], bool]] = []
        for i in range(len(reg_asc) - 1):
            a, b = reg_asc[i], reg_asc[i + 1]
            periods.append((a, b, ((a, b),), False))
        u_k = reg_asc[-1]
        periods.append((u_k, ts.maturity, ((u_k, u_next),), True))
        return periods

    if ts.stub == StubType.LONG_LAST:
        if len(reg_asc) < 2:
            raise ScheduleError(
                "Cannot construct LONG_LAST stub with fewer than two prior grid dates",
                isin=ts.isin,
                context={"stub": str(ts.stub)},
            )
        periods = []
        for i in range(len(reg_asc) - 2):
            a, b = reg_asc[i], reg_asc[i + 1]
            periods.append((a, b, ((a, b),), False))
        u_k_minus_1 = reg_asc[-2]
        u_k = reg_asc[-1]
        periods.append((u_k_minus_1, ts.maturity, ((u_k_minus_1, u_k), (u_k, u_next)), True))
        return periods

    raise ScheduleError(
        f"Unexpected stub type in forward schedule: {ts.stub}",
        isin=ts.isin,
        context={"stub": str(ts.stub)},
    )


def build_schedule(
    ts: BondTermSheet,
    cal: Calendar,
    *,
    max_periods: int = 2400,
) -> tuple[Period, ...]:
    """Build unadjusted accrual periods, quasi-coupon references, payment dates, and ex-dates."""
    eff_freq = ts.freq if ts.freq > 0 else 1
    step_months = 12 // eff_freq

    if ts.stub in (StubType.NONE, StubType.SHORT_FIRST, StubType.LONG_FIRST):
        raw = _build_backward_periods(ts, step_months, max_periods=max_periods)
    else:
        raw = _build_forward_periods(ts, step_months, max_periods=max_periods)

    if len(raw) > max_periods:
        raise ScheduleError(
            f"Schedule has {len(raw)} periods, exceeding max_periods={max_periods}",
            isin=ts.isin,
            context={"n_periods": str(len(raw)), "max_periods": str(max_periods)},
        )

    if ts.first_coupon is not None and raw[0][1] != ts.first_coupon:
        raise ScheduleError(
            "Supplied first_coupon does not match computed schedule first period end",
            isin=ts.isin,
            context={
                "first_coupon": ts.first_coupon.isoformat(),
                "computed": raw[0][1].isoformat(),
            },
        )

    result: list[Period] = []
    prev_end: date | None = None
    for a_start, a_end, quasi, is_stub in raw:
        if a_start >= a_end:
            raise ScheduleError(
                "Non-increasing period boundaries",
                isin=ts.isin,
                context={"start": a_start.isoformat(), "end": a_end.isoformat()},
            )
        if prev_end is not None and a_start != prev_end:
            raise ScheduleError(
                "Discontinuous accrual periods",
                isin=ts.isin,
                context={"prev_end": prev_end.isoformat(), "start": a_start.isoformat()},
            )
        prev_end = a_end
        pay_date = cal.adjust(a_end, ts.bdc)
        if ts.lag.payment_lag_days > 0:
            pay_date = cal.add_business_days(pay_date, ts.lag.payment_lag_days)
        ex_date: date | None = None
        if ts.lag.ex_div_days > 0:
            ex_date = cal.add_business_days(a_end, -ts.lag.ex_div_days)
        result.append(
            Period(
                accrual_start=a_start,
                accrual_end=a_end,
                payment_date=pay_date,
                ex_date=ex_date,
                quasi=quasi,
                is_stub=is_stub,
            )
        )
    return tuple(result)
