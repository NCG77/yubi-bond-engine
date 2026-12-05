"""Shared accrued-interest and discount-timing helpers for float64 and Decimal pricers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Optional

from bond_engine.conventions.daycount import (
    DECIMAL_PRECISION,
    year_fraction,
    year_fraction_decimal,
)
from bond_engine.core.types import (
    CashFlow,
    CompoundingConvention,
    Frequency,
    TermSheet,
)


def find_active_cashflow(
    schedule: tuple[CashFlow, ...],
    settlement_date: date,
) -> Optional[CashFlow]:
    """Return the CashFlow period covering settlement_date, or None if before issue/after maturity."""
    for cf in schedule:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            return cf
    return None


def compute_accrued_interest(
    ts: TermSheet,
    schedule: tuple[CashFlow, ...],
    settlement_date: date,
) -> float:
    """Compute float64 accrued interest at settlement_date."""
    if settlement_date <= ts.issue_date or settlement_date >= ts.maturity_date:
        return 0.0
    if ts.frequency is Frequency.ZERO:
        return 0.0
    active = find_active_cashflow(schedule, settlement_date)
    if active is None or settlement_date == active.accrual_start:
        return 0.0
    accrued_dcf = year_fraction(
        active.accrual_start,
        settlement_date,
        ts.day_count,
        frequency=ts.frequency,
        ref_start=active.ref_start,
        ref_end=active.ref_end,
        maturity_date=ts.maturity_date,
        eom_feb_us=ts.eom_rule,
    )
    return active.notional_before * active.coupon_rate * accrued_dcf


def compute_accrued_interest_decimal(
    ts: TermSheet,
    schedule: tuple[CashFlow, ...],
    settlement_date: date,
    precision: int = DECIMAL_PRECISION,
) -> Decimal:
    """Compute arbitrary-precision Decimal accrued interest at settlement_date."""
    if settlement_date <= ts.issue_date or settlement_date >= ts.maturity_date:
        return Decimal(0)
    if ts.frequency is Frequency.ZERO:
        return Decimal(0)
    active = find_active_cashflow(schedule, settlement_date)
    if active is None or settlement_date == active.accrual_start:
        return Decimal(0)
    accrued_dcf = year_fraction_decimal(
        active.accrual_start,
        settlement_date,
        ts.day_count,
        frequency=ts.frequency,
        ref_start=active.ref_start,
        ref_end=active.ref_end,
        maturity_date=ts.maturity_date,
        eom_feb_us=ts.eom_rule,
        precision=precision,
    )
    with localcontext() as ctx:
        ctx.prec = precision
        return Decimal(str(active.notional_before)) * Decimal(str(active.coupon_rate)) * accrued_dcf


def compute_cashflow_times(
    ts: TermSheet,
    schedule: tuple[CashFlow, ...],
    settlement_date: date,
) -> tuple[list[CashFlow], list[float]]:
    """Return future CashFlows (payment_date > settlement_date) and year times t_i."""
    future = [cf for cf in schedule if cf.payment_date > settlement_date]
    if not future:
        return [], []

    if ts.compounding is CompoundingConvention.STREET and ts.frequency is not Frequency.ZERO:
        freq_val = ts.frequency.value
        active = find_active_cashflow(schedule, settlement_date)
        times: list[float] = []
        if settlement_date < ts.issue_date:
            lead = year_fraction(
                settlement_date,
                future[0].accrual_start,
                ts.day_count,
                frequency=ts.frequency,
                ref_start=future[0].ref_start,
                ref_end=future[0].ref_end,
                maturity_date=ts.maturity_date,
                eom_feb_us=ts.eom_rule,
            )
            cum_years = lead
            for cf in future:
                cum_years += cf.dcf
                times.append(cum_years)
            return future, times

        if active is not None and active in future:
            active_idx = future.index(active)
            for cf in future[:active_idx]:
                t_unpaid = year_fraction(
                    settlement_date,
                    cf.payment_date,
                    ts.day_count,
                    frequency=ts.frequency,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    maturity_date=ts.maturity_date,
                    eom_feb_us=ts.eom_rule,
                )
                times.append(max(t_unpaid, 1.0 / (365.0 * freq_val)))

            rem_dcf = year_fraction(
                settlement_date,
                active.accrual_end,
                ts.day_count,
                frequency=ts.frequency,
                ref_start=active.ref_start,
                ref_end=active.ref_end,
                maturity_date=ts.maturity_date,
                eom_feb_us=ts.eom_rule,
            )
            cum_years = rem_dcf
            times.append(cum_years)
            for cf in future[active_idx + 1 :]:
                cum_years += cf.dcf
                times.append(cum_years)
            return future, times

        # Fallback if settlement falls between accrual_end and adjusted payment_date
        for cf in future:
            t_i = year_fraction(
                settlement_date,
                cf.payment_date,
                ts.day_count,
                frequency=ts.frequency,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                maturity_date=ts.maturity_date,
                eom_feb_us=ts.eom_rule,
            )
            times.append(max(t_i, 1.0 / (365.0 * freq_val)))
        return future, times

    # EXACT_DCF, ANNUAL_XIRR, CONTINUOUS, or ZERO_COUPON
    times = [
        year_fraction(
            settlement_date,
            cf.payment_date,
            ts.day_count,
            frequency=Frequency.ANNUAL if ts.frequency is Frequency.ZERO else ts.frequency,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            maturity_date=ts.maturity_date,
            eom_feb_us=ts.eom_rule,
        )
        for cf in future
    ]
    return future, times


def compute_cashflow_times_decimal(
    ts: TermSheet,
    schedule: tuple[CashFlow, ...],
    settlement_date: date,
    precision: int = DECIMAL_PRECISION,
) -> tuple[list[CashFlow], list[Decimal]]:
    """Decimal counterpart of compute_cashflow_times for exact parity verification."""
    future = [cf for cf in schedule if cf.payment_date > settlement_date]
    if not future:
        return [], []

    with localcontext() as ctx:
        ctx.prec = precision
        if ts.compounding is CompoundingConvention.STREET and ts.frequency is not Frequency.ZERO:
            active = find_active_cashflow(schedule, settlement_date)
            times: list[Decimal] = []
            if settlement_date < ts.issue_date:
                lead = year_fraction_decimal(
                    settlement_date,
                    future[0].accrual_start,
                    ts.day_count,
                    frequency=ts.frequency,
                    ref_start=future[0].ref_start,
                    ref_end=future[0].ref_end,
                    maturity_date=ts.maturity_date,
                    eom_feb_us=ts.eom_rule,
                    precision=precision,
                )
                cum_years = lead
                for cf in future:
                    dcf_d = year_fraction_decimal(
                        cf.accrual_start,
                        cf.accrual_end,
                        ts.day_count,
                        frequency=ts.frequency,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        maturity_date=ts.maturity_date,
                        eom_feb_us=ts.eom_rule,
                        precision=precision,
                    )
                    cum_years += dcf_d
                    times.append(cum_years)
                return future, times

            if active is not None and active in future:
                active_idx = future.index(active)
                freq_val = ts.frequency.value
                min_t = Decimal(1) / Decimal(365 * freq_val)
                for cf in future[:active_idx]:
                    t_unpaid = year_fraction_decimal(
                        settlement_date,
                        cf.payment_date,
                        ts.day_count,
                        frequency=ts.frequency,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        maturity_date=ts.maturity_date,
                        eom_feb_us=ts.eom_rule,
                        precision=precision,
                    )
                    times.append(max(t_unpaid, min_t))

                rem_dcf = year_fraction_decimal(
                    settlement_date,
                    active.accrual_end,
                    ts.day_count,
                    frequency=ts.frequency,
                    ref_start=active.ref_start,
                    ref_end=active.ref_end,
                    maturity_date=ts.maturity_date,
                    eom_feb_us=ts.eom_rule,
                    precision=precision,
                )
                cum_years = rem_dcf
                times.append(cum_years)
                for cf in future[active_idx + 1 :]:
                    dcf_d = year_fraction_decimal(
                        cf.accrual_start,
                        cf.accrual_end,
                        ts.day_count,
                        frequency=ts.frequency,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        maturity_date=ts.maturity_date,
                        eom_feb_us=ts.eom_rule,
                        precision=precision,
                    )
                    cum_years += dcf_d
                    times.append(cum_years)
                return future, times

        times = [
            year_fraction_decimal(
                settlement_date,
                cf.payment_date,
                ts.day_count,
                frequency=Frequency.ANNUAL if ts.frequency is Frequency.ZERO else ts.frequency,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                maturity_date=ts.maturity_date,
                eom_feb_us=ts.eom_rule,
                precision=precision,
            )
            for cf in future
        ]
        return future, times


def effective_compounding_frequency(ts: TermSheet) -> int:
    """Return compounding periods per year m for yield formula (1 + y/m)^(-m*t)."""
    if ts.compounding is CompoundingConvention.ANNUAL_XIRR:
        return 1
    if ts.frequency is Frequency.ZERO:
        return 1
    return ts.frequency.value
