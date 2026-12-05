"""Exact ISDA 2006 / ICMA Rule 251 day-count fraction implementations."""

from __future__ import annotations

import calendar as py_calendar
from datetime import date
from decimal import Decimal, localcontext
from typing import Optional

from bond_engine.calendars.holidays import add_months, is_end_of_month
from bond_engine.core.types import DayCountConvention, Frequency

DECIMAL_PRECISION = 50


def _days_in_year(year: int) -> int:
    return 366 if py_calendar.isleap(year) else 365


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and is_end_of_month(d)


def _icma_terms(
    d1: date,
    d2: date,
    frequency: Frequency,
    ref_start: Optional[date],
    ref_end: Optional[date],
) -> tuple[tuple[int, int], ...]:
    """Compute ICMA Rule 251 rational (numerator, denominator) terms across quasi-periods."""
    freq_val = 1 if frequency is Frequency.ZERO else frequency.value
    months_step = 12 // freq_val

    r_start = ref_start if ref_start is not None else d1
    if ref_end is not None:
        r_end = ref_end
    else:
        r_end = add_months(r_start, months_step, eom_rule=is_end_of_month(r_start), anchor_is_eom=is_end_of_month(r_start))

    if r_end <= r_start:
        raise ValueError("ICMA reference period must satisfy ref_end > ref_start")

    # Fast path: single regular or short period contained inside [r_start, r_end]
    if r_start <= d1 and d2 <= r_end:
        ref_days = (r_end - r_start).days
        return (((d2 - d1).days, freq_val * ref_days),)

    # General path (supports long front/back stubs and multi-year spans):
    # Anchor quasi-coupon grid at r_start / r_end and walk across [d1, d2].
    anchor_eom = is_end_of_month(r_start) and is_end_of_month(r_end)
    terms: list[tuple[int, int]] = []

    # Step backward if d1 < r_start
    cur_start, cur_end = r_start, r_end
    while d1 < cur_start:
        prev_start = add_months(cur_start, -months_step, eom_rule=anchor_eom, anchor_is_eom=anchor_eom)
        cur_end = cur_start
        cur_start = prev_start

    # Walk forward covering [d1, d2]
    while cur_start < d2:
        overlap_start = max(d1, cur_start)
        overlap_end = min(d2, cur_end)
        if overlap_end > overlap_start:
            ref_days = (cur_end - cur_start).days
            terms.append(((overlap_end - overlap_start).days, freq_val * ref_days))
        next_end = add_months(cur_end, months_step, eom_rule=anchor_eom, anchor_is_eom=anchor_eom)
        cur_start, cur_end = cur_end, next_end

    return tuple(terms)


def _year_fraction_terms(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    maturity_date: Optional[date] = None,
    eom_feb_us: bool = False,
) -> tuple[int, tuple[tuple[int, int], ...]]:
    """Return (sign, tuple of (numerator, denominator)) representing exact rational DCF."""
    if d1 == d2:
        return (1, ((0, 1),))
    sign = 1
    if d1 > d2:
        sign = -1
        d1, d2 = d2, d1

    if convention is DayCountConvention.ACT_360:
        return (sign, (((d2 - d1).days, 360),))

    if convention is DayCountConvention.ACT_365F:
        return (sign, (((d2 - d1).days, 365),))

    if convention is DayCountConvention.ACT_ACT_ISDA:
        if d1.year == d2.year:
            return (sign, (((d2 - d1).days, _days_in_year(d1.year)),))
        terms: list[tuple[int, int]] = []
        end_y1 = date(d1.year + 1, 1, 1)
        terms.append(((end_y1 - d1).days, _days_in_year(d1.year)))
        full_years = d2.year - d1.year - 1
        if full_years > 0:
            terms.append((full_years, 1))
        start_y2 = date(d2.year, 1, 1)
        if d2 > start_y2:
            terms.append(((d2 - start_y2).days, _days_in_year(d2.year)))
        return (sign, tuple(terms))

    if convention is DayCountConvention.ACT_ACT_ICMA:
        return (sign, _icma_terms(d1, d2, frequency, ref_start, ref_end))

    day1, month1, year1 = d1.day, d1.month, d1.year
    day2, month2, year2 = d2.day, d2.month, d2.year

    if convention is DayCountConvention.THIRTY_360_US:
        if eom_feb_us and _is_last_day_of_feb(d1):
            if _is_last_day_of_feb(d2):
                day2 = 30
            day1 = 30
        if day1 == 31:
            day1 = 30
        if day2 == 31 and day1 == 30:
            day2 = 30
        num = 360 * (year2 - year1) + 30 * (month2 - month1) + (day2 - day1)
        return (sign, ((num, 360),))

    if convention is DayCountConvention.THIRTY_E_360:
        if day1 == 31:
            day1 = 30
        if day2 == 31:
            day2 = 30
        num = 360 * (year2 - year1) + 30 * (month2 - month1) + (day2 - day1)
        return (sign, ((num, 360),))

    if convention is DayCountConvention.THIRTY_E_360_ISDA:
        if day1 == 31 or _is_last_day_of_feb(d1):
            day1 = 30
        if day2 == 31 or (_is_last_day_of_feb(d2) and d2 != maturity_date):
            day2 = 30
        num = 360 * (year2 - year1) + 30 * (month2 - month1) + (day2 - day1)
        return (sign, ((num, 360),))

    raise ValueError(f"Unsupported DayCountConvention: {convention}")


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    maturity_date: Optional[date] = None,
    eom_feb_us: bool = False,
) -> float:
    """Compute IEEE-754 float64 day-count fraction between d1 and d2."""
    sign, terms = _year_fraction_terms(
        d1,
        d2,
        convention,
        frequency=frequency,
        ref_start=ref_start,
        ref_end=ref_end,
        maturity_date=maturity_date,
        eom_feb_us=eom_feb_us,
    )
    total = 0.0
    for num, den in terms:
        total += num / den
    return sign * total


def year_fraction_decimal(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    maturity_date: Optional[date] = None,
    eom_feb_us: bool = False,
    precision: int = DECIMAL_PRECISION,
) -> Decimal:
    """Compute arbitrary-precision Decimal day-count fraction between d1 and d2."""
    sign, terms = _year_fraction_terms(
        d1,
        d2,
        convention,
        frequency=frequency,
        ref_start=ref_start,
        ref_end=ref_end,
        maturity_date=maturity_date,
        eom_feb_us=eom_feb_us,
    )
    with localcontext() as ctx:
        ctx.prec = precision
        total = Decimal(0)
        for num, den in terms:
            total += Decimal(num) / Decimal(den)
        return total if sign > 0 else -total
