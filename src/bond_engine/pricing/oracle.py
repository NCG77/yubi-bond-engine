"""50-digit arbitrary-precision Decimal reference oracle for numerical parity verification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Optional

from bond_engine.conventions.daycount import DECIMAL_PRECISION, year_fraction_decimal
from bond_engine.core.types import CashFlow, CompoundingConvention, Frequency, TermSheet
from bond_engine.market.curves import YieldCurve
from bond_engine.pricing.common import (
    compute_accrued_interest_decimal,
    compute_cashflow_times_decimal,
    effective_compounding_frequency,
)
from bond_engine.schedules.generator import generate_schedule


@dataclass(frozen=True)
class DecimalPricingResult:
    """Arbitrary-precision reference valuation metrics."""

    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def _decimal_cashflow_amount(ts: TermSheet, cf: CashFlow, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        if ts.frequency is Frequency.ZERO:
            return Decimal(str(cf.principal_amount))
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
        coupon_d = Decimal(str(cf.notional_before)) * Decimal(str(cf.coupon_rate)) * dcf_d
        return coupon_d + Decimal(str(cf.principal_amount))


def price_bond_decimal(
    ts: TermSheet,
    settlement_date: date,
    ytm: Decimal | float | str,
    *,
    schedule: Optional[tuple[CashFlow, ...]] = None,
    curve: Optional[YieldCurve] = None,
    precision: int = DECIMAL_PRECISION,
) -> DecimalPricingResult:
    """Compute exact Decimal clean/dirty price, duration, convexity, and DV01."""
    sched = schedule or generate_schedule(ts, curve=curve)
    with localcontext() as ctx:
        ctx.prec = precision
        y = ytm if isinstance(ytm, Decimal) else Decimal(str(ytm))
        accrued = compute_accrued_interest_decimal(ts, sched, settlement_date, precision=precision)
        future, times = compute_cashflow_times_decimal(ts, sched, settlement_date, precision=precision)

        if not future:
            zero = Decimal(0)
            return DecimalPricingResult(zero, zero, zero, zero, zero, zero, zero)

        dirty = Decimal(0)
        weighted_t = Decimal(0)
        convexity_sum = Decimal(0)
        m = Decimal(effective_compounding_frequency(ts))

        if ts.compounding is CompoundingConvention.CONTINUOUS:
            for cf, t in zip(future, times):
                amt = _decimal_cashflow_amount(ts, cf, precision)
                df = (-y * t).exp()
                pv = amt * df
                dirty += pv
                weighted_t += t * pv
                convexity_sum += (t * t) * pv
            mac_dur = weighted_t / dirty if dirty > 0 else Decimal(0)
            mod_dur = mac_dur
            conv = convexity_sum / dirty if dirty > 0 else Decimal(0)
        else:
            base = Decimal(1) + y / m
            if base <= 0:
                raise ValueError(f"Yield {y} causes non-positive compounding base (1 + y/m <= 0)")
            for cf, t in zip(future, times):
                amt = _decimal_cashflow_amount(ts, cf, precision)
                df = base ** (-m * t)
                pv = amt * df
                dirty += pv
                weighted_t += t * pv
                convexity_sum += t * (t + Decimal(1) / m) * pv
            mac_dur = weighted_t / dirty if dirty > 0 else Decimal(0)
            mod_dur = mac_dur / base if dirty > 0 else Decimal(0)
            conv = (convexity_sum / (dirty * base * base)) if dirty > 0 else Decimal(0)

        clean = dirty - accrued
        dv01 = mod_dur * dirty * Decimal("0.0001")
        return DecimalPricingResult(
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            convexity=conv,
            dv01=dv01,
        )


def solve_ytm_decimal(
    ts: TermSheet,
    settlement_date: date,
    target_clean_price: Decimal | float | str,
    *,
    schedule: Optional[tuple[CashFlow, ...]] = None,
    curve: Optional[YieldCurve] = None,
    precision: int = DECIMAL_PRECISION,
    tol: Decimal = Decimal("1e-28"),
) -> Decimal:
    """Solve YTM to 28+ digits using safeguarded Decimal Newton-Raphson + bisection."""
    sched = schedule or generate_schedule(ts, curve=curve)
    with localcontext() as ctx:
        ctx.prec = precision
        clean_target = (
            target_clean_price if isinstance(target_clean_price, Decimal) else Decimal(str(target_clean_price))
        )
        accrued = compute_accrued_interest_decimal(ts, sched, settlement_date, precision=precision)
        dirty_target = clean_target + accrued
        if dirty_target <= 0:
            raise ValueError("Target dirty price must be strictly positive")

        m = Decimal(effective_compounding_frequency(ts))
        low = -m + Decimal("1e-6") if ts.compounding is not CompoundingConvention.CONTINUOUS else Decimal("-0.99")
        high = Decimal("2.50")

        def f(y_val: Decimal) -> tuple[Decimal, Decimal]:
            res = price_bond_decimal(ts, settlement_date, y_val, schedule=sched, precision=precision)
            err = res.dirty_price - dirty_target
            deriv = -res.modified_duration * res.dirty_price
            return err, deriv

        while f(high)[0] > 0:
            high *= Decimal(2)
            if high > Decimal("100"):
                raise ValueError("Unable to bracket YTM upper bound")

        y = Decimal(str(max(0.001, ts.coupon_rate)))
        if y <= low or y >= high:
            y = (low + high) / Decimal(2)

        for _ in range(120):
            err, deriv = f(y)
            if abs(err) <= tol:
                return y
            if err > 0:
                low = max(low, y)
            else:
                high = min(high, y)
            if deriv != 0:
                cand = y - err / deriv
            else:
                cand = (low + high) / Decimal(2)
            if cand <= low or cand >= high:
                cand = (low + high) / Decimal(2)
            if abs(cand - y) <= tol:
                return cand
            y = cand

        return y
