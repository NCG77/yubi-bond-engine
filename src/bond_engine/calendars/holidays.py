"""Deterministic holiday calendars, end-of-month arithmetic, and date rolling."""

from __future__ import annotations

import calendar as py_calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

from bond_engine.core.types import BusinessDayConvention


def last_day_of_month(year: int, month: int) -> int:
    """Return the calendar last day (28..31) for the given year and month."""
    return py_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == last_day_of_month(d.year, d.month)


def add_months(
    d: date,
    months: int,
    *,
    eom_rule: bool = False,
    anchor_is_eom: bool = False,
) -> date:
    """Shift a date by an integer number of months, respecting EOM preservation."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    max_day = last_day_of_month(target_year, target_month)
    if eom_rule and anchor_is_eom:
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable business-day calendar with O(1) holiday lookup."""

    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    fixed_annual_holidays: tuple[tuple[int, int], ...] = ()
    observe_weekend_fixed: bool = False
    weekend_days: frozenset[int] = frozenset({5, 6})  # Saturday=5, Sunday=6

    def is_business_day(self, d: date) -> bool:
        """Return True iff d is neither a weekend nor a configured holiday."""
        if d.weekday() in self.weekend_days:
            return False
        if d in self.holidays:
            return False
        if (d.month, d.day) in self.fixed_annual_holidays:
            return False
        if self.observe_weekend_fixed:
            # Standard US/UK observed rule: Sat -> Fri, Sun -> Mon
            next_day = d + timedelta(days=1)
            prev_day = d - timedelta(days=1)
            if d.weekday() == 4 and (next_day.month, next_day.day) in self.fixed_annual_holidays:
                return False
            if d.weekday() == 0 and (prev_day.month, prev_day.day) in self.fixed_annual_holidays:
                return False
        return True

    def with_holidays(self, extra_dates: Iterable[date]) -> "HolidayCalendar":
        """Return a new HolidayCalendar adding explicit holiday dates."""
        return HolidayCalendar(
            name=self.name,
            holidays=self.holidays | frozenset(extra_dates),
            fixed_annual_holidays=self.fixed_annual_holidays,
            observe_weekend_fixed=self.observe_weekend_fixed,
            weekend_days=self.weekend_days,
        )


_BUILTIN_CALENDARS: dict[str, HolidayCalendar] = {
    "WEEKEND_ONLY": HolidayCalendar(name="WEEKEND_ONLY"),
    "INDIA_NSE_CCIL": HolidayCalendar(
        name="INDIA_NSE_CCIL",
        fixed_annual_holidays=(
            (1, 26),   # Republic Day
            (5, 1),    # Maharashtra Day
            (8, 15),   # Independence Day
            (10, 2),   # Gandhi Jayanti
            (12, 25),  # Christmas
        ),
        observe_weekend_fixed=False,
    ),
    "US_SIFMA": HolidayCalendar(
        name="US_SIFMA",
        fixed_annual_holidays=(
            (1, 1),    # New Year's Day
            (6, 19),   # Juneteenth
            (7, 4),    # Independence Day
            (11, 11),  # Veterans Day
            (12, 25),  # Christmas
        ),
        observe_weekend_fixed=True,
    ),
    "TARGET2": HolidayCalendar(
        name="TARGET2",
        fixed_annual_holidays=(
            (1, 1),
            (5, 1),
            (12, 25),
            (12, 26),
        ),
        observe_weekend_fixed=False,
    ),
}


def get_calendar(name: str) -> HolidayCalendar:
    """Resolve a built-in holiday calendar by name."""
    key = name.upper()
    if key not in _BUILTIN_CALENDARS:
        raise ValueError(f"Unknown calendar '{name}'. Available: {sorted(_BUILTIN_CALENDARS)}")
    return _BUILTIN_CALENDARS[key]


def _step_to_business_day(d: date, step: int, calendar: HolidayCalendar) -> date:
    cur = d
    delta = timedelta(days=step)
    while not calendar.is_business_day(cur):
        cur += delta
    return cur


def adjust_date(
    d: date,
    bdc: BusinessDayConvention,
    calendar: HolidayCalendar | str = "WEEKEND_ONLY",
) -> date:
    """Adjust a date according to the specified business-day convention."""
    if bdc is BusinessDayConvention.UNADJUSTED:
        return d
    cal = get_calendar(calendar) if isinstance(calendar, str) else calendar
    if cal.is_business_day(d):
        return d

    if bdc is BusinessDayConvention.FOLLOWING:
        return _step_to_business_day(d, 1, cal)
    if bdc is BusinessDayConvention.PRECEDING:
        return _step_to_business_day(d, -1, cal)
    if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
        candidate = _step_to_business_day(d, 1, cal)
        if candidate.month != d.month:
            return _step_to_business_day(d, -1, cal)
        return candidate
    if bdc is BusinessDayConvention.MODIFIED_PRECEDING:
        candidate = _step_to_business_day(d, -1, cal)
        if candidate.month != d.month:
            return _step_to_business_day(d, 1, cal)
        return candidate

    raise ValueError(f"Unsupported BusinessDayConvention: {bdc}")
