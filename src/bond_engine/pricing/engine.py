"""High-throughput deterministic NumPy pricing engine, batch SoA pricer, and root solvers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
import time
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq

from bond_engine.core.types import (
    BatchPricingResult,
    CashFlow,
    CompoundingConvention,
    Frequency,
    OptionType,
    PricingResult,
    TermSheet,
)
from bond_engine.market.curves import YieldCurve
from bond_engine.pricing.common import (
    compute_accrued_interest,
    compute_cashflow_times,
    effective_compounding_frequency,
)
from bond_engine.pricing.lattice import price_option_embedded_bond
from bond_engine.schedules.generator import generate_schedule


@dataclass(frozen=True)
class PreparedBond:
    """Contiguous NumPy cash-flow arrays ready for zero-allocation batch valuation."""

    bond_id: str
    term_sheet: TermSheet
    settlement_date: date
    cf_times: np.ndarray
    cf_amounts: np.ndarray
    accrued_interest: float
    compounding: CompoundingConvention
    comp_freq: int


def prepare_bond(
    ts: TermSheet,
    settlement_date: date,
    *,
    curve: Optional[YieldCurve] = None,
    schedule: Optional[tuple[CashFlow, ...]] = None,
) -> PreparedBond:
    """Compile a TermSheet into contiguous NumPy arrays for high-throughput pricing."""
    sched = schedule or generate_schedule(ts, curve=curve)
    accrued = compute_accrued_interest(ts, sched, settlement_date)
    future, times = compute_cashflow_times(ts, sched, settlement_date)
    cf_times = np.asarray(times, dtype=np.float64)
    cf_amounts = np.asarray([cf.total_amount for cf in future], dtype=np.float64)
    return PreparedBond(
        bond_id=ts.bond_id,
        term_sheet=ts,
        settlement_date=settlement_date,
        cf_times=cf_times,
        cf_amounts=cf_amounts,
        accrued_interest=accrued,
        compounding=ts.compounding,
        comp_freq=effective_compounding_frequency(ts),
    )


def _eval_prepared_at_yield(pb: PreparedBond, ytm: float) -> tuple[float, float, float, float]:
    """Return (dirty_price, mac_duration, mod_duration, convexity) for a PreparedBond."""
    if pb.cf_times.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    t = pb.cf_times
    amt = pb.cf_amounts

    if pb.compounding is CompoundingConvention.CONTINUOUS:
        dfs = np.exp(-ytm * t)
        pvs = amt * dfs
        dirty = float(np.sum(pvs))
        if dirty <= 0.0:
            return dirty, 0.0, 0.0, 0.0
        mac_dur = float(np.sum(t * pvs)) / dirty
        mod_dur = mac_dur
        conv = float(np.sum((t * t) * pvs)) / dirty
        return dirty, mac_dur, mod_dur, conv

    m = float(pb.comp_freq)
    base = 1.0 + ytm / m
    if base <= 0.0:
        raise ValueError(f"Yield {ytm} causes non-positive compounding base (1 + y/m <= 0)")
    dfs = np.power(base, -m * t)
    pvs = amt * dfs
    dirty = float(np.sum(pvs))
    if dirty <= 0.0:
        return dirty, 0.0, 0.0, 0.0
    mac_dur = float(np.sum(t * pvs)) / dirty
    mod_dur = mac_dur / base
    conv = float(np.sum(t * (t + 1.0 / m) * pvs)) / (dirty * base * base)
    return dirty, mac_dur, mod_dur, conv


def _eval_prepared_on_curve(
    pb: PreparedBond,
    curve: YieldCurve,
    z_spread: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return (dirty_price, mac_duration, mod_duration, convexity) using curve + continuous z_spread."""
    if pb.cf_times.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    t = pb.cf_times
    amt = pb.cf_amounts
    curve_dfs = curve.discount_factors(t)
    dfs = curve_dfs * np.exp(-z_spread * t) if z_spread != 0.0 else curve_dfs
    pvs = amt * dfs
    dirty = float(np.sum(pvs))
    if dirty <= 0.0:
        return dirty, 0.0, 0.0, 0.0
    mac_dur = float(np.sum(t * pvs)) / dirty
    conv = float(np.sum((t * t) * pvs)) / dirty
    return dirty, mac_dur, mac_dur, conv


def solve_ytm(
    pb: PreparedBond,
    target_clean_price: float,
    *,
    tol: float = 1e-12,
    max_iter: int = 60,
) -> float:
    """Solve YTM from clean price via safeguarded Newton-Raphson with Brent fallback."""
    if pb.cf_times.size == 0:
        raise ValueError(f"Bond {pb.bond_id} has no future cash flows after {pb.settlement_date}")

    dirty_target = target_clean_price + pb.accrued_interest
    if dirty_target <= 0.0:
        raise ValueError("Target dirty price must be strictly positive")

    m = float(pb.comp_freq)
    low = -0.20 if pb.compounding is CompoundingConvention.CONTINUOUS else max(-0.20, -0.5 * m)
    high = 1.00

    def residual(y: float) -> float:
        dirty, _, _, _ = _eval_prepared_at_yield(pb, y)
        return dirty - dirty_target

    while residual(high) > 0.0:
        high *= 2.0
        if high > 50.0:
            raise ValueError("Unable to bracket upper YTM bound")

    while residual(low) < 0.0:
        if pb.compounding is CompoundingConvention.CONTINUOUS:
            low -= 0.5
            if low < -20.0:
                raise ValueError("Unable to bracket lower YTM bound")
        else:
            low = 0.5 * (low - m)
            if low <= -m + 1e-9:
                raise ValueError("Unable to bracket lower YTM bound")

    # Initial guess based on coupon rate
    y = max(low + 1e-4, min(high - 1e-4, max(0.01, pb.term_sheet.coupon_rate)))
    for _ in range(max_iter):
        dirty, _, mod_dur, _ = _eval_prepared_at_yield(pb, y)
        err = dirty - dirty_target
        if abs(err) <= tol * max(1.0, dirty_target):
            return y
        if err > 0.0:
            low = max(low, y)
        else:
            high = min(high, y)
        deriv = -mod_dur * dirty
        cand = y - err / deriv if abs(deriv) > 1e-14 else 0.5 * (low + high)
        if cand <= low or cand >= high or not math.isfinite(cand):
            cand = 0.5 * (low + high)
        if abs(cand - y) <= tol:
            return cand
        y = cand

    return float(brentq(residual, low, high, xtol=tol, rtol=tol, maxiter=100))


def solve_z_spread(
    pb: PreparedBond,
    curve: YieldCurve,
    target_clean_price: float,
    *,
    tol: float = 1e-12,
) -> float:
    """Solve continuous zero-volatility spread (Z-spread) over YieldCurve."""
    if pb.cf_times.size == 0:
        raise ValueError(f"Bond {pb.bond_id} has no future cash flows after {pb.settlement_date}")
    dirty_target = target_clean_price + pb.accrued_interest
    if dirty_target <= 0.0:
        raise ValueError("Target dirty price must be strictly positive")

    def residual(z: float) -> float:
        dirty, _, _, _ = _eval_prepared_on_curve(pb, curve, z_spread=z)
        return dirty - dirty_target

    lo, hi = -0.50, 1.50
    while residual(hi) > 0.0 and hi < 20.0:
        hi *= 2.0
    while residual(lo) < 0.0 and lo > -5.0:
        lo *= 2.0

    return float(brentq(residual, lo, hi, xtol=tol, rtol=tol, maxiter=100))


def price_bond(
    ts: TermSheet,
    settlement_date: date,
    *,
    ytm: Optional[float] = None,
    clean_price: Optional[float] = None,
    curve: Optional[YieldCurve] = None,
    z_spread: float = 0.0,
    compute_krds: bool = False,
    krd_tenors: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
) -> PricingResult:
    """Price a bond from YTM, market Clean Price, or YieldCurve (including embedded options)."""
    provided = sum(x is not None for x in (ytm, clean_price, curve))
    if provided == 0:
        raise ValueError("Provide one of: ytm, clean_price, or curve")

    schedule = generate_schedule(ts, curve=curve)
    pb = prepare_bond(ts, settlement_date, curve=curve, schedule=schedule)

    if pb.cf_times.size == 0:
        return PricingResult(
            bond_id=ts.bond_id,
            settlement_date=settlement_date,
            clean_price=0.0,
            dirty_price=0.0,
            accrued_interest=0.0,
            clean_pct_par=0.0,
            dirty_pct_par=0.0,
            ytm=None,
            z_spread=None,
            macaulay_duration=0.0,
            modified_duration=0.0,
            effective_duration=0.0,
            convexity=0.0,
            effective_convexity=0.0,
            dv01=0.0,
        )

    # Embedded option valuation via calibrated BDT short-rate lattice when priced off a curve
    if curve is not None and ts.option_type is not OptionType.NONE and ytm is None and clean_price is None:
        shifted_curve = curve.shifted(z_spread * 1e4) if z_spread != 0.0 else curve
        lat = price_option_embedded_bond(ts, settlement_date, shifted_curve, schedule=schedule)
        resolved_ytm = solve_ytm(pb, lat.clean_price)
        _, mac_dur, mod_dur, conv = _eval_prepared_at_yield(pb, resolved_ytm)
        return PricingResult(
            bond_id=ts.bond_id,
            settlement_date=settlement_date,
            clean_price=lat.clean_price,
            dirty_price=lat.dirty_price,
            accrued_interest=lat.accrued_interest,
            clean_pct_par=100.0 * lat.clean_price / ts.face_value,
            dirty_pct_par=100.0 * lat.dirty_price / ts.face_value,
            ytm=resolved_ytm,
            z_spread=z_spread,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            effective_duration=lat.effective_duration,
            convexity=conv,
            effective_convexity=lat.effective_convexity,
            dv01=lat.effective_duration * lat.dirty_price * 1e-4,
            option_value=lat.option_value,
            option_free_clean_price=lat.option_free_clean_price,
        )

    eff_dur: Optional[float] = None
    eff_conv: Optional[float] = None
    krds: Optional[dict[float, float]] = None
    resolved_z: Optional[float] = z_spread if curve is not None else None

    if clean_price is not None:
        resolved_ytm = solve_ytm(pb, clean_price)
        dirty, mac_dur, mod_dur, conv = _eval_prepared_at_yield(pb, resolved_ytm)
        if curve is not None:
            resolved_z = solve_z_spread(pb, curve, clean_price)
    elif ytm is not None:
        resolved_ytm = ytm
        dirty, mac_dur, mod_dur, conv = _eval_prepared_at_yield(pb, resolved_ytm)
        if curve is not None:
            resolved_z = solve_z_spread(pb, curve, dirty - pb.accrued_interest)
    else:
        assert curve is not None
        dirty, mac_dur, mod_dur, conv = _eval_prepared_on_curve(pb, curve, z_spread=z_spread)
        clean = dirty - pb.accrued_interest
        resolved_ytm = solve_ytm(pb, clean)
        _, mac_dur, mod_dur, conv = _eval_prepared_at_yield(pb, resolved_ytm)

        # Curve effective duration and convexity via +/- 1 bps parallel bump
        bump_bps = 1.0
        dy = bump_bps * 1e-4
        dirty_up, _, _, _ = _eval_prepared_on_curve(pb, curve.shifted(bump_bps), z_spread=z_spread)
        dirty_dn, _, _, _ = _eval_prepared_on_curve(pb, curve.shifted(-bump_bps), z_spread=z_spread)
        eff_dur = (dirty_dn - dirty_up) / (2.0 * dirty * dy)
        eff_conv = (dirty_dn + dirty_up - 2.0 * dirty) / (dirty * dy * dy)

        if compute_krds:
            krds = {}
            for k_tenor in krd_tenors:
                c_up = curve.key_rate_shifted(k_tenor, bump_bps, krd_tenors)
                c_dn = curve.key_rate_shifted(k_tenor, -bump_bps, krd_tenors)
                d_up, _, _, _ = _eval_prepared_on_curve(pb, c_up, z_spread=z_spread)
                d_dn, _, _, _ = _eval_prepared_on_curve(pb, c_dn, z_spread=z_spread)
                krds[k_tenor] = (d_dn - d_up) / (2.0 * dirty * dy)

    clean = dirty - pb.accrued_interest
    dv01 = mod_dur * dirty * 1e-4

    return PricingResult(
        bond_id=ts.bond_id,
        settlement_date=settlement_date,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=pb.accrued_interest,
        clean_pct_par=100.0 * clean / ts.face_value,
        dirty_pct_par=100.0 * dirty / ts.face_value,
        ytm=resolved_ytm,
        z_spread=resolved_z,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        effective_duration=eff_dur,
        convexity=conv,
        effective_convexity=eff_conv,
        dv01=dv01,
        option_value=0.0,
        option_free_clean_price=clean,
        key_rate_durations=krds,
    )


def price_batch_vectorized(
    prepared_bonds: Sequence[PreparedBond],
    *,
    yields: Optional[np.ndarray] = None,
    curve: Optional[YieldCurve] = None,
    z_spreads: Optional[np.ndarray] = None,
) -> BatchPricingResult:
    """Price N heterogeneous PreparedBonds in a single contiguous SIMD NumPy pass."""
    t0 = time.perf_counter()
    n_bonds = len(prepared_bonds)
    if n_bonds == 0:
        return BatchPricingResult((), (), (), (), (), (), (), (), 0.0)

    if yields is None and curve is None:
        raise ValueError("Provide either yields array or a YieldCurve for batch valuation")

    lengths = np.fromiter((pb.cf_times.size for pb in prepared_bonds), dtype=np.int64, count=n_bonds)
    active_mask = lengths > 0
    total_cfs = int(np.sum(lengths))

    bond_ids = tuple(pb.bond_id for pb in prepared_bonds)
    accrued_arr = np.fromiter((pb.accrued_interest for pb in prepared_bonds), dtype=np.float64, count=n_bonds)

    if total_cfs == 0:
        zeros = tuple(0.0 for _ in range(n_bonds))
        elapsed = (time.perf_counter() - t0) * 1e3
        return BatchPricingResult(bond_ids, zeros, zeros, tuple(accrued_arr.tolist()), zeros, zeros, zeros, zeros, elapsed)

    # Concatenate into contiguous SoA buffers
    all_times = np.concatenate([pb.cf_times for pb in prepared_bonds if pb.cf_times.size > 0])
    all_amounts = np.concatenate([pb.cf_amounts for pb in prepared_bonds if pb.cf_times.size > 0])

    active_lengths = lengths[active_mask]
    active_offsets = np.zeros(active_lengths.size, dtype=np.int64)
    if active_lengths.size > 1:
        active_offsets[1:] = np.cumsum(active_lengths[:-1])

    if curve is not None:
        dfs = curve.discount_factors(all_times)
        if z_spreads is not None:
            z_arr = np.asarray(z_spreads, dtype=np.float64)[active_mask]
            cf_z = np.repeat(z_arr, active_lengths)
            dfs = dfs * np.exp(-cf_z * all_times)
        pvs = all_amounts * dfs
        dirty_active = np.add.reduceat(pvs, active_offsets)
        wt_active = np.add.reduceat(all_times * pvs, active_offsets)
        conv_active = np.add.reduceat((all_times * all_times) * pvs, active_offsets)
        mac_active = np.where(dirty_active > 0.0, wt_active / dirty_active, 0.0)
        mod_active = mac_active
        conv_res_active = np.where(dirty_active > 0.0, conv_active / dirty_active, 0.0)
    else:
        assert yields is not None
        y_arr = np.asarray(yields, dtype=np.float64)[active_mask]
        m_arr = np.fromiter(
            (pb.comp_freq for pb, ok in zip(prepared_bonds, active_mask) if ok),
            dtype=np.float64,
            count=active_lengths.size,
        )
        cont_arr = np.fromiter(
            (pb.compounding is CompoundingConvention.CONTINUOUS for pb, ok in zip(prepared_bonds, active_mask) if ok),
            dtype=bool,
            count=active_lengths.size,
        )
        cf_y = np.repeat(y_arr, active_lengths)
        cf_m = np.repeat(m_arr, active_lengths)
        cf_cont = np.repeat(cont_arr, active_lengths)

        bases = np.where(cf_cont, 1.0, 1.0 + cf_y / cf_m)
        if np.any((~cf_cont) & (bases <= 0.0)):
            raise ValueError("Yield array contains values with 1 + y/m <= 0")

        dfs = np.where(cf_cont, np.exp(-cf_y * all_times), np.power(bases, -cf_m * all_times))
        pvs = all_amounts * dfs
        dirty_active = np.add.reduceat(pvs, active_offsets)
        wt_active = np.add.reduceat(all_times * pvs, active_offsets)
        conv_term = np.where(cf_cont, all_times * all_times, all_times * (all_times + 1.0 / cf_m))
        conv_raw_active = np.add.reduceat(conv_term * pvs, active_offsets)

        mac_active = np.where(dirty_active > 0.0, wt_active / dirty_active, 0.0)
        base_bond = np.where(cont_arr, 1.0, 1.0 + y_arr / m_arr)
        mod_active = mac_active / base_bond
        conv_res_active = np.where(dirty_active > 0.0, conv_raw_active / (dirty_active * base_bond * base_bond), 0.0)

    dirty_full = np.zeros(n_bonds, dtype=np.float64)
    mac_full = np.zeros(n_bonds, dtype=np.float64)
    mod_full = np.zeros(n_bonds, dtype=np.float64)
    conv_full = np.zeros(n_bonds, dtype=np.float64)

    dirty_full[active_mask] = dirty_active
    mac_full[active_mask] = mac_active
    mod_full[active_mask] = mod_active
    conv_full[active_mask] = conv_res_active

    clean_full = dirty_full - accrued_arr
    dv01_full = mod_full * dirty_full * 1e-4

    elapsed = (time.perf_counter() - t0) * 1e3
    return BatchPricingResult(
        bond_ids=bond_ids,
        clean_prices=tuple(clean_full.tolist()),
        dirty_prices=tuple(dirty_full.tolist()),
        accrued_interests=tuple(accrued_arr.tolist()),
        macaulay_durations=tuple(mac_full.tolist()),
        modified_durations=tuple(mod_full.tolist()),
        convexities=tuple(conv_full.tolist()),
        dv01s=tuple(dv01_full.tolist()),
        elapsed_ms=elapsed,
    )


class BondPricingEngine:
    """High-level stateful facade for single-bond, batch, and curve valuation."""

    def __init__(self, curve: Optional[YieldCurve] = None) -> None:
        self.curve = curve

    def prepare_batch(
        self,
        term_sheets: Sequence[TermSheet],
        settlement_date: date,
    ) -> list[PreparedBond]:
        """Compile term sheets into contiguous NumPy PreparedBond objects."""
        return [prepare_bond(ts, settlement_date, curve=self.curve) for ts in term_sheets]

    def price(
        self,
        ts: TermSheet,
        settlement_date: date,
        *,
        ytm: Optional[float] = None,
        clean_price: Optional[float] = None,
        z_spread: float = 0.0,
        compute_krds: bool = False,
    ) -> PricingResult:
        """Price a single bond using the configured curve or explicit yield/price."""
        return price_bond(
            ts,
            settlement_date,
            ytm=ytm,
            clean_price=clean_price,
            curve=self.curve,
            z_spread=z_spread,
            compute_krds=compute_krds,
        )

    def price_batch(
        self,
        prepared_bonds: Sequence[PreparedBond],
        *,
        yields: Optional[np.ndarray] = None,
        z_spreads: Optional[np.ndarray] = None,
    ) -> BatchPricingResult:
        """Price a batch of PreparedBonds via SIMD NumPy vectorization."""
        return price_batch_vectorized(
            prepared_bonds,
            yields=yields,
            curve=self.curve if yields is None else None,
            z_spreads=z_spreads,
        )
