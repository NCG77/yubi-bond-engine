"""Calibrated Black-Derman-Toy (BDT) binomial short-rate lattice for callable/puttable bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from bond_engine.conventions.daycount import year_fraction
from bond_engine.core.types import (
    CashFlow,
    Frequency,
    OptionExercise,
    OptionType,
    TermSheet,
)
from bond_engine.market.curves import YieldCurve
from bond_engine.pricing.common import compute_accrued_interest
from bond_engine.schedules.generator import generate_schedule


@dataclass(frozen=True)
class LatticePricingResult:
    """Valuation and effective risk output from short-rate lattice induction."""

    dirty_price: float
    clean_price: float
    accrued_interest: float
    option_free_dirty_price: float
    option_free_clean_price: float
    option_value: float
    effective_duration: float
    effective_convexity: float


def _calibrate_bdt_tree(
    curve: YieldCurve,
    n_steps: int,
    dt: float,
    sigma: float,
) -> np.ndarray:
    """Build and calibrate an n_steps+1 binomial short-rate lattice to exact curve DFs."""
    rates = np.zeros((n_steps, n_steps), dtype=np.float64)
    sqrt_dt = math.sqrt(dt)
    vol_factor = math.exp(2.0 * sigma * sqrt_dt)

    # Step 0
    df1 = max(float(curve.discount_factors(dt)), 1e-12)
    r0 = -math.log(df1) / dt
    rates[0, 0] = r0

    ad_prices = np.array([1.0], dtype=np.float64)

    for i in range(1, n_steps):
        # Propagate Arrow-Debreu state prices from step i-1 to i
        next_ad = np.zeros(i + 1, dtype=np.float64)
        step_dfs = np.exp(-rates[i - 1, :i] * dt)
        weighted = 0.5 * ad_prices * step_dfs
        next_ad[:i] += weighted
        next_ad[1 : i + 1] += weighted
        ad_prices = next_ad

        target_df = max(float(curve.discount_factors((i + 1) * dt)), 1e-12)
        j_mult = np.power(vol_factor, np.arange(i + 1, dtype=np.float64))

        # Check if implied forward is positive (sum(ad) > target_df)
        sum_ad = float(np.sum(ad_prices))
        if sum_ad > target_df * (1.0 + 1e-10):
            def obj_lognormal(u: float) -> float:
                return float(np.sum(ad_prices * np.exp(-(u * j_mult) * dt)) - target_df)

            lo, hi = 1e-8, 2.0
            while obj_lognormal(hi) > 0.0 and hi < 64.0:
                hi *= 2.0
            u_star = float(brentq(obj_lognormal, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=80))
            rates[i, : i + 1] = u_star * j_mult
        else:
            # Fallback to normal additive spread when local forward rate <= 0
            shift_vec = 2.0 * np.arange(i + 1, dtype=np.float64) * max(sigma, 1e-4) * sqrt_dt
            def obj_normal(u: float) -> float:
                return float(np.sum(ad_prices * np.exp(-(u + shift_vec) * dt)) - target_df)

            u_star = float(brentq(obj_normal, -0.5, 1.0, xtol=1e-12, rtol=1e-12, maxiter=80))
            rates[i, : i + 1] = u_star + shift_vec

    return rates


def _map_exercise_strikes(
    exercises: tuple[OptionExercise, ...],
    settlement_date: date,
    ts: TermSheet,
    n_steps: int,
    dt: float,
    t_horizon: float,
) -> dict[int, float]:
    """Map American/Bermudan exercise dates onto lattice step indices."""
    if not exercises:
        return {}
    sorted_ex = sorted(exercises, key=lambda ex: ex.exercise_date)
    step_strikes: dict[int, float] = {}
    freq = Frequency.ANNUAL if ts.frequency is Frequency.ZERO else ts.frequency

    # Support step-down call/put schedules (effective from exercise_date until next strike)
    resolved: list[tuple[float, float]] = []
    for ex in sorted_ex:
        t_ex = year_fraction(settlement_date, ex.exercise_date, ts.day_count, frequency=freq, maturity_date=ts.maturity_date)
        if t_ex <= t_horizon + 1e-9:
            resolved.append((max(0.0, t_ex), ex.strike_price * (ts.face_value / 100.0)))

    if not resolved:
        return {}

    for step in range(1, n_steps):
        t_step = step * dt
        active_strike: Optional[float] = None
        for t_ex, strike in resolved:
            if t_step >= t_ex - 0.5 * dt:
                active_strike = strike
        if active_strike is not None:
            step_strikes[step] = active_strike
    return step_strikes


def _run_backward_induction(
    rates: np.ndarray,
    dt: float,
    cf_by_step: np.ndarray,
    call_strikes: dict[int, float],
    put_strikes: dict[int, float],
    accrued_by_step: np.ndarray,
    apply_options: bool,
) -> float:
    n_steps = rates.shape[0]
    values = np.full(n_steps + 1, cf_by_step[n_steps], dtype=np.float64)

    for i in range(n_steps - 1, -1, -1):
        dfs = np.exp(-rates[i, : i + 1] * dt)
        hold = 0.5 * (values[: i + 1] + values[1 : i + 2]) * dfs

        if apply_options and i > 0:
            if i in call_strikes:
                dirty_call = call_strikes[i] + accrued_by_step[i]
                hold = np.minimum(hold, dirty_call)
            if i in put_strikes:
                dirty_put = put_strikes[i] + accrued_by_step[i]
                hold = np.maximum(hold, dirty_put)

        values[: i + 1] = hold + cf_by_step[i]

    return float(values[0])


def _price_lattice_single(
    ts: TermSheet,
    settlement_date: date,
    curve: YieldCurve,
    schedule: tuple[CashFlow, ...],
    steps_per_year: int,
) -> tuple[float, float, float]:
    freq = Frequency.ANNUAL if ts.frequency is Frequency.ZERO else ts.frequency
    future = [cf for cf in schedule if cf.payment_date > settlement_date]
    if not future:
        return 0.0, 0.0, 0.0

    t_horizon = year_fraction(
        settlement_date,
        future[-1].payment_date,
        ts.day_count,
        frequency=freq,
        maturity_date=ts.maturity_date,
    )
    if t_horizon <= 0.0:
        return 0.0, 0.0, 0.0

    n_steps = max(16, min(240, int(round(t_horizon * steps_per_year))))
    dt = t_horizon / n_steps

    cf_by_step = np.zeros(n_steps + 1, dtype=np.float64)
    for cf in future:
        t_cf = year_fraction(
            settlement_date,
            cf.payment_date,
            ts.day_count,
            frequency=freq,
            maturity_date=ts.maturity_date,
        )
        step_idx = max(1, min(n_steps, int(round(t_cf / dt))))
        cf_by_step[step_idx] += cf.total_amount

    # Approximate accrued interest along lattice steps via linear interpolation across coupon intervals
    accrued_by_step = np.zeros(n_steps + 1, dtype=np.float64)
    cf_times = [
        (
            year_fraction(settlement_date, cf.accrual_start, ts.day_count, frequency=freq),
            year_fraction(settlement_date, cf.accrual_end, ts.day_count, frequency=freq),
            cf.coupon_amount,
        )
        for cf in future
    ]
    for step in range(1, n_steps):
        t_s = step * dt
        for t0, t1, c_amt in cf_times:
            if t0 <= t_s < t1 and t1 > t0:
                accrued_by_step[step] = c_amt * ((t_s - t0) / (t1 - t0))
                break

    rates = _calibrate_bdt_tree(curve, n_steps, dt, ts.short_rate_volatility)

    use_call = ts.option_type in (OptionType.CALLABLE, OptionType.CALLABLE_PUTTABLE)
    use_put = ts.option_type in (OptionType.PUTTABLE, OptionType.CALLABLE_PUTTABLE)
    call_strikes = (
        _map_exercise_strikes(ts.call_schedule, settlement_date, ts, n_steps, dt, t_horizon)
        if use_call
        else {}
    )
    put_strikes = (
        _map_exercise_strikes(ts.put_schedule, settlement_date, ts, n_steps, dt, t_horizon)
        if use_put
        else {}
    )

    straight_dirty = _run_backward_induction(
        rates, dt, cf_by_step, call_strikes, put_strikes, accrued_by_step, apply_options=False
    )
    embedded_dirty = _run_backward_induction(
        rates, dt, cf_by_step, call_strikes, put_strikes, accrued_by_step, apply_options=True
    )
    accrued_0 = compute_accrued_interest(ts, schedule, settlement_date)
    return embedded_dirty, straight_dirty, accrued_0


def price_option_embedded_bond(
    ts: TermSheet,
    settlement_date: date,
    curve: YieldCurve,
    *,
    schedule: Optional[tuple[CashFlow, ...]] = None,
    steps_per_year: int = 12,
    bump_bps: float = 10.0,
) -> LatticePricingResult:
    """Price a callable/puttable bond on a calibrated BDT short-rate tree with OAS/effective risk."""
    sched = schedule or generate_schedule(ts, curve=curve)
    dirty, straight_dirty, accrued = _price_lattice_single(ts, settlement_date, curve, sched, steps_per_year)

    if dirty <= 0.0:
        return LatticePricingResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    dy = bump_bps * 1e-4
    dirty_up, _, _ = _price_lattice_single(ts, settlement_date, curve.shifted(bump_bps), sched, steps_per_year)
    dirty_dn, _, _ = _price_lattice_single(ts, settlement_date, curve.shifted(-bump_bps), sched, steps_per_year)

    eff_dur = (dirty_dn - dirty_up) / (2.0 * dirty * dy)
    eff_conv = (dirty_dn + dirty_up - 2.0 * dirty) / (dirty * dy * dy)

    return LatticePricingResult(
        dirty_price=dirty,
        clean_price=dirty - accrued,
        accrued_interest=accrued,
        option_free_dirty_price=straight_dirty,
        option_free_clean_price=straight_dirty - accrued,
        option_value=dirty - straight_dirty,
        effective_duration=eff_dur,
        effective_convexity=eff_conv,
    )
