"""Business-day calendars and date-rolling conventions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from yubi_bond.enums import BDC
from yubi_bond.exceptions import ScheduleError

_MAX_ROLL_STEPS = 366


@dataclass(frozen=True, slots=True)
class Calendar:
    holidays: frozenset[date] = frozenset()
    weekend: frozenset[int] = frozenset({5, 6})

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _step(self, d: date, delta_days: int) -> date:
        cur = d
        for _ in range(_MAX_ROLL_STEPS):
            if self.is_business_day(cur):
                return cur
            cur += timedelta(days=delta_days)
        raise ScheduleError(
            "Exceeded maximum calendar roll steps without finding a business day",
            context={"date": d.isoformat()},
        )

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc == BDC.UNADJUSTED:
            return d
        if bdc == BDC.FOLLOWING:
            return self._step(d, 1)
        if bdc == BDC.PRECEDING:
            return self._step(d, -1)
        if bdc == BDC.MODIFIED_FOLLOWING:
            rolled = self._step(d, 1)
            if rolled.month != d.month:
                return self._step(d, -1)
            return rolled
        raise ScheduleError(f"Unsupported BDC: {bdc}", context={"bdc": str(bdc)})

    def add_business_days(self, d: date, n: int) -> date:
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            found = False
            for _ in range(_MAX_ROLL_STEPS):
                cur += timedelta(days=step)
                if self.is_business_day(cur):
                    found = True
                    break
            if not found:
                raise ScheduleError(
                    "Exceeded maximum calendar steps in add_business_days",
                    context={"date": d.isoformat(), "n": str(n)},
                )
            remaining -= 1
        return cur
