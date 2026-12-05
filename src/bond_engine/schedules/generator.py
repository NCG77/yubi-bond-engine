"""Deterministic coupon and principal cash-flow schedule generator."""

from __future__ import annotations

from datetime import date
from typing import Optional

from bond_engine.calendars.holidays import (
    HolidayCalendar,
    add_months,
    adjust_date,
    get_calendar,
    is_end_of_month,
)
from bond_engine.conventions.daycount import year_fraction
from bond_engine.core.types import (
    BondType,
    CashFlow,
    Frequency,
    StubType,
    TermSheet,
)
from bond_engine.market.curves import YieldCurve


def _generate_unadjusted_boundaries(ts: TermSheet) -> list[tuple[date, date, date, date]]:
    """Generate unadjusted (accrual_start, accrual_end, ref_start, ref_end) intervals."""
    freq = ts.frequency
    months_step = freq.months_per_period
    eom = ts.eom_rule

    # Explicit front and/or back anchors
    if ts.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
        anchor_date = ts.first_coupon_date or ts.issue_date
        anchor_eom = eom and is_end_of_month(anchor_date)
        dates: list[date] = [ts.issue_date]
        if ts.first_coupon_date is not None and ts.first_coupon_date > ts.issue_date:
            dates.append(ts.first_coupon_date)
        k = 1
        end_limit = ts.penultimate_coupon_date or ts.maturity_date
        while True:
            nxt = add_months(anchor_date, k * months_step, eom_rule=eom, anchor_is_eom=anchor_eom)
            if nxt >= end_limit:
                break
            dates.append(nxt)
            k += 1
        if ts.penultimate_coupon_date is not None and ts.penultimate_coupon_date > dates[-1]:
            dates.append(ts.penultimate_coupon_date)
        if ts.stub_type is StubType.LONG_BACK and len(dates) >= 2 and dates[-1] < ts.maturity_date:
            # Merge last regular stub into a long back period if not anchored explicitly by penultimate
            if ts.penultimate_coupon_date is None and len(dates) >= 3:
                dates.pop()
        if dates[-1] < ts.maturity_date:
            dates.append(ts.maturity_date)

        intervals: list[tuple[date, date, date, date]] = []
        for idx in range(len(dates) - 1):
            u_start, u_end = dates[idx], dates[idx + 1]
            if idx == 0 and ts.first_coupon_date is not None:
                r_end = u_end
                r_start = add_months(u_end, -months_step, eom_rule=eom, anchor_is_eom=is_end_of_month(u_end) and eom)
            elif idx == len(dates) - 2 and u_end == ts.maturity_date:
                r_start = u_start
                r_end = add_months(u_start, months_step, eom_rule=eom, anchor_is_eom=anchor_eom)
            else:
                r_start, r_end = u_start, u_end
            intervals.append((u_start, u_end, r_start, r_end))
        return intervals

    # Default backward generation (SHORT_FRONT, LONG_FRONT, NONE)
    end_anchor = ts.penultimate_coupon_date or ts.maturity_date
    anchor_eom = eom and is_end_of_month(end_anchor)
    rev_dates: list[date] = []
    if ts.penultimate_coupon_date is not None:
        rev_dates.append(ts.maturity_date)
    rev_dates.append(end_anchor)

    front_limit = ts.first_coupon_date or ts.issue_date
    k = 1
    while True:
        prev = add_months(end_anchor, -k * months_step, eom_rule=eom, anchor_is_eom=anchor_eom)
        if prev <= front_limit:
            break
        rev_dates.append(prev)
        k += 1

    if ts.first_coupon_date is not None and ts.first_coupon_date < rev_dates[-1]:
        rev_dates.append(ts.first_coupon_date)
    elif ts.stub_type is StubType.LONG_FRONT and ts.first_coupon_date is None and len(rev_dates) >= 2:
        # Merge initial partial period with the first full period
        if rev_dates[-1] > ts.issue_date:
            rev_dates.pop()

    if rev_dates[-1] > ts.issue_date:
        rev_dates.append(ts.issue_date)

    dates = list(reversed(rev_dates))
    intervals = []
    for idx in range(len(dates) - 1):
        u_start, u_end = dates[idx], dates[idx + 1]
        if idx == 0:
            r_end = u_end
            r_start = add_months(u_end, -months_step, eom_rule=eom, anchor_is_eom=anchor_eom)
            # If exact regular period, r_start == u_start automatically
        elif idx == len(dates) - 2 and ts.penultimate_coupon_date is not None:
            r_start = u_start
            r_end = add_months(u_start, months_step, eom_rule=eom, anchor_is_eom=anchor_eom)
        else:
            r_start, r_end = u_start, u_end
        intervals.append((u_start, u_end, r_start, r_end))
    return intervals


def _resolve_period_rate(
    ts: TermSheet,
    accrual_start: date,
    accrual_end: date,
    curve: Optional[YieldCurve],
) -> float:
    if ts.bond_type is BondType.ZERO_COUPON or ts.frequency is Frequency.ZERO:
        return 0.0
    if ts.bond_type is BondType.STEP_UP and ts.step_schedule:
        active_rate = ts.coupon_rate
        for eff_date, step_rate in sorted(ts.step_schedule, key=lambda x: x[0]):
            if eff_date <= accrual_start:
                active_rate = step_rate
        return active_rate
    if ts.bond_type is BondType.FLOATING:
        if curve is not None and accrual_end > curve.reference_date:
            t1 = max(0.0, year_fraction(curve.reference_date, accrual_start, ts.day_count, frequency=ts.frequency))
            t2 = max(t1 + 1e-4, year_fraction(curve.reference_date, accrual_end, ts.day_count, frequency=ts.frequency))
            fwd = curve.forward_rate(t1, t2, simple=True)
            raw_rate = fwd + ts.floating_spread
        else:
            raw_rate = ts.coupon_rate + ts.floating_spread
        if ts.floating_floor is not None:
            raw_rate = max(raw_rate, ts.floating_floor)
        if ts.floating_cap is not None:
            raw_rate = min(raw_rate, ts.floating_cap)
        return raw_rate
    return ts.coupon_rate


def generate_schedule(
    ts: TermSheet,
    *,
    curve: Optional[YieldCurve] = None,
    calendar: Optional[HolidayCalendar] = None,
) -> tuple[CashFlow, ...]:
    """Generate the complete deterministic cash-flow schedule for a TermSheet."""
    cal = calendar or get_calendar(ts.calendar_name)
    redemption_multiplier = ts.redemption_price / 100.0

    if ts.bond_type is BondType.ZERO_COUPON or ts.frequency is Frequency.ZERO:
        pay_date = adjust_date(ts.maturity_date, ts.business_day_convention, cal)
        acc_start = adjust_date(ts.issue_date, ts.business_day_convention, cal) if ts.adjust_accrual_dates else ts.issue_date
        acc_end = pay_date if ts.adjust_accrual_dates else ts.maturity_date
        dcf = year_fraction(
            acc_start,
            acc_end,
            ts.day_count,
            frequency=Frequency.ANNUAL,
            maturity_date=ts.maturity_date,
        )
        principal = ts.face_value * redemption_multiplier
        return (
            CashFlow(
                period_index=1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                ref_start=acc_start,
                ref_end=acc_end,
                coupon_rate=0.0,
                notional_before=ts.face_value,
                coupon_amount=0.0,
                principal_amount=principal,
                total_amount=principal,
                dcf=dcf,
            ),
        )

    raw_intervals = _generate_unadjusted_boundaries(ts)
    n_periods = len(raw_intervals)

    # Pre-compute principal amortization per period index
    amort_by_idx = [0.0] * n_periods
    if ts.amortization_schedule:
        # Map each explicit amortization event to the closest period payment date
        unadj_ends = [iv[1] for iv in raw_intervals]
        used_fraction = 0.0
        for amort_date, frac in sorted(ts.amortization_schedule, key=lambda x: x[0]):
            best_idx = min(range(n_periods), key=lambda i: abs((unadj_ends[i] - amort_date).days))
            amort_by_idx[best_idx] += ts.face_value * frac
            used_fraction += frac
        remaining_frac = max(0.0, 1.0 - used_fraction)
        amort_by_idx[-1] += ts.face_value * remaining_frac * redemption_multiplier
    elif ts.bond_type is BondType.AMORTIZING:
        amort_count = min(ts.equal_amortization_periods, n_periods) if ts.equal_amortization_periods > 0 else n_periods
        start_idx = n_periods - amort_count
        slice_principal = ts.face_value / amort_count
        for i in range(start_idx, n_periods):
            amort_by_idx[i] = slice_principal if i < n_periods - 1 else (ts.face_value - slice_principal * (amort_count - 1)) * redemption_multiplier
    else:
        amort_by_idx[-1] = ts.face_value * redemption_multiplier

    cash_flows: list[CashFlow] = []
    outstanding_notional = ts.face_value

    for idx, (u_start, u_end, r_start, r_end) in enumerate(raw_intervals):
        pay_date = adjust_date(u_end, ts.business_day_convention, cal)
        if ts.adjust_accrual_dates:
            acc_start = adjust_date(u_start, ts.business_day_convention, cal)
            acc_end = pay_date
            ref_s = adjust_date(r_start, ts.business_day_convention, cal)
            ref_e = adjust_date(r_end, ts.business_day_convention, cal)
        else:
            acc_start, acc_end = u_start, u_end
            ref_s, ref_e = r_start, r_end

        dcf = year_fraction(
            acc_start,
            acc_end,
            ts.day_count,
            frequency=ts.frequency,
            ref_start=ref_s,
            ref_end=ref_e,
            maturity_date=ts.maturity_date,
            eom_feb_us=ts.eom_rule,
        )
        period_rate = _resolve_period_rate(ts, acc_start, acc_end, curve)
        coupon_amt = outstanding_notional * period_rate * dcf
        principal_amt = amort_by_idx[idx]
        total_amt = coupon_amt + principal_amt

        cash_flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                ref_start=ref_s,
                ref_end=ref_e,
                coupon_rate=period_rate,
                notional_before=outstanding_notional,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                dcf=dcf,
            )
        )
        # Reduce outstanding notional by scheduled par principal repayment (adjusted for final redemption)
        if idx < n_periods - 1:
            outstanding_notional = max(0.0, outstanding_notional - principal_amt)
        else:
            outstanding_notional = 0.0

    return tuple(cash_flows)
