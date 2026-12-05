"""Unit tests for business-day calendars and date-rolling conventions."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from yubi_bond.calendars import Calendar
from yubi_bond.enums import BDC
from yubi_bond.exceptions import ScheduleError


def test_calendar_business_days_and_bdc() -> None:
    hols = frozenset({date(2026, 1, 1), date(2026, 5, 29)})
    cal = Calendar(holidays=hols)

    assert cal.is_business_day(date(2026, 1, 1)) is False  # holiday
    assert cal.is_business_day(date(2026, 1, 3)) is False  # Saturday
    assert cal.is_business_day(date(2026, 1, 2)) is True   # Friday

    # UNADJUSTED keeps weekend/holiday
    assert cal.adjust(date(2026, 1, 3), BDC.UNADJUSTED) == date(2026, 1, 3)
    # FOLLOWING rolls Saturday -> Monday
    assert cal.adjust(date(2026, 1, 3), BDC.FOLLOWING) == date(2026, 1, 5)
    # PRECEDING rolls Sunday -> Friday
    assert cal.adjust(date(2026, 1, 4), BDC.PRECEDING) == date(2026, 1, 2)
    # MODIFIED_FOLLOWING: 2026-05-30 (Sat), 2026-05-31 (Sun) -> June 1 crosses month -> rolls Preceding past May 29 holiday to May 28!
    assert cal.adjust(date(2026, 5, 30), BDC.MODIFIED_FOLLOWING) == date(2026, 5, 28)

    assert cal.add_business_days(date(2026, 1, 2), 0) == date(2026, 1, 2)
    assert cal.add_business_days(date(2026, 1, 2), 2) == date(2026, 1, 6)
    assert cal.add_business_days(date(2026, 1, 2), -1) == date(2025, 12, 31)


def test_calendar_max_roll_guard_raises_schedule_error() -> None:
    start = date(2026, 1, 1)
    all_days = frozenset(start + timedelta(days=k) for k in range(400))
    cal = Calendar(holidays=all_days)
    with pytest.raises(ScheduleError):
        cal.adjust(start, BDC.FOLLOWING)
    with pytest.raises(ScheduleError):
        cal.add_business_days(start, 1)
