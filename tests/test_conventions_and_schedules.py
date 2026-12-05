"""Unit and edge-case tests for calendars, day-count conventions, and cash-flow schedules."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.calendars.holidays import add_months, adjust_date, get_calendar
from bond_engine.conventions.daycount import year_fraction, year_fraction_decimal
from bond_engine.core.types import (
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
    TermSheet,
)
from bond_engine.schedules.generator import generate_schedule


def test_business_day_conventions_and_month_boundary() -> None:
    cal = get_calendar("WEEKEND_ONLY")
    # 2026-05-30 is Saturday, 2026-05-31 is Sunday
    sat = date(2026, 5, 30)
    assert adjust_date(sat, BusinessDayConvention.UNADJUSTED, cal) == sat
    assert adjust_date(sat, BusinessDayConvention.FOLLOWING, cal) == date(2026, 6, 1)
    assert adjust_date(sat, BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(2026, 5, 29)
    assert adjust_date(sat, BusinessDayConvention.PRECEDING, cal) == date(2026, 5, 29)

    # 2026-08-01 is Saturday; PRECEDING crosses to July 31, MODIFIED_PRECEDING rolls forward to Aug 3
    aug_sat = date(2026, 8, 1)
    assert adjust_date(aug_sat, BusinessDayConvention.PRECEDING, cal) == date(2026, 7, 31)
    assert adjust_date(aug_sat, BusinessDayConvention.MODIFIED_PRECEDING, cal) == date(2026, 8, 3)


def test_holiday_calendars_and_eom_roll() -> None:
    india = get_calendar("INDIA_NSE_CCIL")
    # Aug 15, 2026 is Saturday; Jan 26, 2026 is Monday (Republic Day)
    assert not india.is_business_day(date(2026, 1, 26))
    assert adjust_date(date(2026, 1, 26), BusinessDayConvention.FOLLOWING, india) == date(2026, 1, 27)

    # EOM preservation across leap and non-leap February
    assert add_months(date(2024, 2, 29), 12, eom_rule=True, anchor_is_eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 12, eom_rule=True, anchor_is_eom=True) == date(2026, 2, 28)
    assert add_months(date(2023, 2, 28), 12, eom_rule=True, anchor_is_eom=True) == date(2024, 2, 29)


def test_day_count_conventions_leap_and_feb_rules() -> None:
    d1 = date(2024, 1, 1)
    d2 = date(2025, 1, 1)
    # 2024 is leap year (366 days)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(1.0, abs=1e-15)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(366.0 / 365.0, abs=1e-15)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(366.0 / 360.0, abs=1e-15)

    # 30E/360 ISDA Feb-29 maturity rule
    s = date(2024, 2, 29)
    e = date(2024, 3, 31)
    assert year_fraction(s, e, DayCountConvention.THIRTY_E_360) == pytest.approx((30 + (30 - 29)) / 360.0, abs=1e-15)
    assert year_fraction(s, e, DayCountConvention.THIRTY_E_360_ISDA, maturity_date=date(2025, 3, 31)) == pytest.approx(
        30.0 / 360.0, abs=1e-15
    )

    # Decimal parity on ICMA long stub
    icma_f = year_fraction(
        date(2025, 1, 15),
        date(2025, 12, 30),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=Frequency.SEMI_ANNUAL,
        ref_start=date(2025, 6, 30),
        ref_end=date(2025, 12, 30),
    )
    icma_d = year_fraction_decimal(
        date(2025, 1, 15),
        date(2025, 12, 30),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=Frequency.SEMI_ANNUAL,
        ref_start=date(2025, 6, 30),
        ref_end=date(2025, 12, 30),
    )
    assert isinstance(icma_d, Decimal)
    assert abs(icma_f - float(icma_d)) < 1e-15
    assert 0.9 < icma_f < 1.0


def test_schedule_stubs_stepup_and_amortizing_conservation() -> None:
    # Short front stub: issue 2025-03-15, maturity 2026-12-15, semi-annual
    ts_stub = TermSheet(
        bond_id="STUB-SF",
        issue_date=date(2025, 3, 15),
        maturity_date=date(2026, 12, 15),
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        stub_type=StubType.SHORT_FRONT,
    )
    sched_sf = generate_schedule(ts_stub)
    assert len(sched_sf) == 4
    assert sched_sf[0].accrual_start == date(2025, 3, 15)
    assert sched_sf[0].accrual_end == date(2025, 6, 15)
    assert sched_sf[0].dcf < 0.5

    # Long front stub merges partial into first full period
    ts_long = ts_stub.model_copy(update={"bond_id": "STUB-LF", "stub_type": StubType.LONG_FRONT})
    sched_lf = generate_schedule(ts_long)
    assert len(sched_lf) == 3
    assert sched_lf[0].accrual_end == date(2025, 12, 15)
    assert sched_lf[0].dcf > 0.5

    # Step-up coupon schedule
    ts_step = TermSheet(
        bond_id="STEP-1",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.06,
        frequency=Frequency.ANNUAL,
        bond_type=BondType.STEP_UP,
        step_schedule=((date(2025, 1, 1), 0.06), (date(2027, 1, 1), 0.085)),
    )
    sched_step = generate_schedule(ts_step)
    assert [round(cf.coupon_rate, 4) for cf in sched_step] == [0.06, 0.06, 0.085]

    # Amortizing principal conservation
    ts_amort = TermSheet(
        bond_id="AMORT-1",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        face_value=1000.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        bond_type=BondType.AMORTIZING,
        equal_amortization_periods=4,
    )
    sched_amort = generate_schedule(ts_amort)
    assert len(sched_amort) == 4
    assert sum(cf.principal_amount for cf in sched_amort) == pytest.approx(1000.0, abs=1e-12)
    assert sched_amort[0].notional_before == pytest.approx(1000.0)
    assert sched_amort[1].notional_before == pytest.approx(750.0)
    assert sched_amort[3].coupon_amount < sched_amort[0].coupon_amount
