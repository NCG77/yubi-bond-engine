"""Deterministic portfolio generator, numerical parity audit, and latency/throughput benchmarks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta
import os
import random
import time
from typing import Any

import numpy as np
import psutil

from bond_engine.core.types import (
    BondType,
    BusinessDayConvention,
    CompoundingConvention,
    DayCountConvention,
    Frequency,
    InvestorCohort,
    OptionExercise,
    OptionType,
    StubType,
    TermSheet,
)
from bond_engine.elasticity.demand import (
    MultiCohortDemandModel,
    analyze_primary_issuance,
)
from bond_engine.market.curves import (
    ParInstrument,
    YieldCurve,
    bootstrap_par_curve,
    fit_nelson_siegel_svensson,
)
from bond_engine.pricing.engine import (
    BondPricingEngine,
    PreparedBond,
    prepare_bond,
    price_batch_vectorized,
    price_bond,
    solve_ytm,
)
from bond_engine.pricing.oracle import price_bond_decimal


def build_reference_curve(ref_date: date) -> tuple[YieldCurve, YieldCurve, float]:
    """Bootstrap an Indian/global benchmark par curve and fit an NSS curve; return (bootstrapped, nss, rmse_bps)."""
    market_quotes = [
        ParInstrument(0.25, 0.0645, is_deposit=True),
        ParInstrument(0.50, 0.0660, is_deposit=True),
        ParInstrument(1.00, 0.0675, is_deposit=True),
        ParInstrument(2.00, 0.0692, frequency=2),
        ParInstrument(3.00, 0.0705, frequency=2),
        ParInstrument(5.00, 0.0718, frequency=2),
        ParInstrument(7.00, 0.0725, frequency=2),
        ParInstrument(10.0, 0.0732, frequency=2),
        ParInstrument(15.0, 0.0740, frequency=2),
        ParInstrument(30.0, 0.0745, frequency=2),
    ]
    bootstrapped = bootstrap_par_curve(ref_date, market_quotes)
    tenors = bootstrapped.tenors
    zeros = bootstrapped.pillars_zero_rates
    nss_curve = fit_nelson_siegel_svensson(ref_date, tenors, zeros)
    nss_zeros = nss_curve.zero_rates(tenors)
    rmse_bps = float(np.sqrt(np.mean((nss_zeros - zeros) ** 2)) * 1e4)
    return bootstrapped, nss_curve, rmse_bps


def generate_diverse_portfolio(
    n_bonds: int,
    *,
    settlement_date: date,
    seed: int = 20261205,
    include_options: bool = False,
) -> list[TermSheet]:
    """Generate a deterministic heterogeneous portfolio spanning conventions and term sheets."""
    rng = random.Random(seed)
    day_counts = list(DayCountConvention)
    bdcs = list(BusinessDayConvention)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    stubs = [StubType.SHORT_FRONT, StubType.LONG_FRONT, StubType.SHORT_BACK, StubType.LONG_BACK]
    calendars = ["WEEKEND_ONLY", "INDIA_NSE_CCIL", "US_SIFMA", "TARGET2"]

    portfolio: list[TermSheet] = []
    for i in range(n_bonds):
        issue_offset_days = rng.randint(15, 730)
        issue_dt = settlement_date - timedelta(days=issue_offset_days)
        tenor_days = rng.randint(120, 365 * 20)
        mat_dt = settlement_date + timedelta(days=tenor_days)
        dc = day_counts[i % len(day_counts)]
        bdc = bdcs[i % len(bdcs)]
        cal = calendars[i % len(calendars)]
        stub = stubs[i % len(stubs)]
        coupon = round(rng.uniform(0.035, 0.115), 4)

        kind_roll = i % 10
        if kind_roll == 0:
            ts = TermSheet(
                bond_id=f"YUBI-ZERO-{i:05d}",
                issue_date=issue_dt,
                maturity_date=mat_dt,
                face_value=100.0,
                coupon_rate=0.0,
                frequency=Frequency.ZERO,
                day_count=dc,
                business_day_convention=bdc,
                calendar_name=cal,
                bond_type=BondType.ZERO_COUPON,
            )
        elif kind_roll == 1:
            mid_dt = issue_dt + timedelta(days=(mat_dt - issue_dt).days // 2)
            ts = TermSheet(
                bond_id=f"YUBI-STEP-{i:05d}",
                issue_date=issue_dt,
                maturity_date=mat_dt,
                face_value=100.0,
                coupon_rate=coupon,
                frequency=Frequency.SEMI_ANNUAL,
                day_count=dc,
                business_day_convention=bdc,
                calendar_name=cal,
                stub_type=stub,
                bond_type=BondType.STEP_UP,
                step_schedule=((issue_dt, coupon), (mid_dt, round(coupon + 0.015, 4))),
            )
        elif kind_roll == 2:
            ts = TermSheet(
                bond_id=f"YUBI-FLT-{i:05d}",
                issue_date=issue_dt,
                maturity_date=mat_dt,
                face_value=100.0,
                coupon_rate=coupon,
                frequency=Frequency.QUARTERLY,
                day_count=dc,
                business_day_convention=bdc,
                calendar_name=cal,
                bond_type=BondType.FLOATING,
                floating_spread=0.0125,
                floating_floor=0.04,
                floating_cap=0.14,
            )
        elif kind_roll == 3:
            ts = TermSheet(
                bond_id=f"YUBI-AMORT-{i:05d}",
                issue_date=issue_dt,
                maturity_date=mat_dt,
                face_value=100.0,
                coupon_rate=coupon,
                frequency=Frequency.SEMI_ANNUAL,
                day_count=dc,
                business_day_convention=bdc,
                calendar_name=cal,
                bond_type=BondType.AMORTIZING,
                equal_amortization_periods=4,
            )
        elif include_options and kind_roll == 4 and (mat_dt - settlement_date).days > 400:
            call_dt = settlement_date + timedelta(days=(mat_dt - settlement_date).days // 2)
            ts = TermSheet(
                bond_id=f"YUBI-CALL-{i:05d}",
                issue_date=issue_dt,
                maturity_date=mat_dt,
                face_value=100.0,
                coupon_rate=coupon,
                frequency=Frequency.SEMI_ANNUAL,
                day_count=dc,
                business_day_convention=bdc,
                calendar_name=cal,
                option_type=OptionType.CALLABLE,
                call_schedule=(OptionExercise(exercise_date=call_dt, strike_price=101.0),),
                short_rate_volatility=0.18,
            )
        else:
            freq = freqs[i % len(freqs)]
            ts = TermSheet(
                bond_id=f"YUBI-FIX-{i:05d}",
                issue_date=issue_dt,
                maturity_date=mat_dt,
                face_value=100.0,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                business_day_convention=bdc,
                calendar_name=cal,
                stub_type=stub,
                compounding=CompoundingConvention.STREET if i % 2 == 0 else CompoundingConvention.EXACT_DCF,
            )
        portfolio.append(ts)
    return portfolio


def run_throughput_benchmark(
    n_bonds: int = 10_000,
    *,
    settlement_date: date = date(2026, 6, 15),
) -> dict[str, Any]:
    """Measure schedule preparation, vectorized SIMD batch throughput, and single-bond latency percentiles."""
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    curve, _, _ = build_reference_curve(settlement_date)
    portfolio = generate_diverse_portfolio(n_bonds, settlement_date=settlement_date, include_options=False)

    t_prep_start = time.perf_counter()
    prepared: list[PreparedBond] = [prepare_bond(ts, settlement_date, curve=curve) for ts in portfolio]
    prep_ms = (time.perf_counter() - t_prep_start) * 1e3

    total_cfs = sum(pb.cf_times.size for pb in prepared)
    rng = np.random.default_rng(42)
    yields = rng.uniform(0.04, 0.12, size=n_bonds)

    # Warmup
    _ = price_batch_vectorized(prepared[: min(200, n_bonds)], yields=yields[: min(200, n_bonds)])

    # Measured SIMD batch valuation (yield-based and curve-based)
    batch_yield_res = price_batch_vectorized(prepared, yields=yields)
    batch_curve_res = price_batch_vectorized(prepared, curve=curve)

    # Per-bond scalar latency percentiles across 1,000 bonds
    sample_n = min(1_000, n_bonds)
    latencies_us = np.empty(sample_n, dtype=np.float64)
    for idx in range(sample_n):
        ts = portfolio[idx]
        t0 = time.perf_counter_ns()
        _ = price_bond(ts, settlement_date, ytm=float(yields[idx]))
        latencies_us[idx] = (time.perf_counter_ns() - t0) / 1e3

    rss_after_mb = proc.memory_info().rss / (1024 * 1024)

    yield_throughput = n_bonds / max(batch_yield_res.elapsed_ms / 1e3, 1e-9)
    curve_throughput = n_bonds / max(batch_curve_res.elapsed_ms / 1e3, 1e-9)

    return {
        "n_bonds": n_bonds,
        "total_cashflows": int(total_cfs),
        "prepare_ms": round(prep_ms, 2),
        "prepare_throughput_bonds_per_sec": round(n_bonds / max(prep_ms / 1e3, 1e-9), 1),
        "vectorized_yield_batch_ms": round(batch_yield_res.elapsed_ms, 3),
        "vectorized_yield_throughput_bonds_per_sec": round(yield_throughput, 1),
        "vectorized_curve_batch_ms": round(batch_curve_res.elapsed_ms, 3),
        "vectorized_curve_throughput_bonds_per_sec": round(curve_throughput, 1),
        "scalar_full_price_p50_us": round(float(np.percentile(latencies_us, 50)), 2),
        "scalar_full_price_p95_us": round(float(np.percentile(latencies_us, 95)), 2),
        "scalar_full_price_p99_us": round(float(np.percentile(latencies_us, 99)), 2),
        "rss_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 2),
    }


def run_end_to_end_evaluation() -> dict[str, Any]:
    """Run complete market bootstrapping, parity audit, option lattice, elasticity, concurrency, and benchmarks."""
    t_start = time.perf_counter()
    settlement = date(2026, 6, 15)
    boot_curve, nss_curve, nss_rmse_bps = build_reference_curve(settlement)
    engine = BondPricingEngine(curve=boot_curve)

    # 1. Heterogeneous evaluation portfolio + Decimal-50 numerical parity
    parity_portfolio = generate_diverse_portfolio(200, settlement_date=settlement, seed=777, include_options=False)
    rng = np.random.default_rng(777)
    test_yields = rng.uniform(0.04, 0.13, size=len(parity_portfolio))

    prepared_parity = engine.prepare_batch(parity_portfolio, settlement)
    vec_batch = engine.price_batch(prepared_parity, yields=test_yields)

    max_rel_err_price = 0.0
    max_abs_err_ytm = 0.0
    max_clean_accrued_identity_err = 0.0

    for i, ts in enumerate(parity_portfolio):
        y = float(test_yields[i])
        dec_res = price_bond_decimal(ts, settlement, y, curve=boot_curve)
        vec_dirty = vec_batch.dirty_prices[i]
        dec_dirty = float(dec_res.dirty_price)
        rel_err = abs(vec_dirty - dec_dirty) / max(abs(dec_dirty), 1e-12)
        max_rel_err_price = max(max_rel_err_price, rel_err)

        identity_err = abs(vec_batch.dirty_prices[i] - (vec_batch.clean_prices[i] + vec_batch.accrued_interests[i]))
        max_clean_accrued_identity_err = max(max_clean_accrued_identity_err, identity_err)

        solved_y = solve_ytm(prepared_parity[i], vec_batch.clean_prices[i])
        max_abs_err_ytm = max(max_abs_err_ytm, abs(solved_y - y))

    # 2. Embedded option lattice verification (Callable <= Straight <= Puttable)
    base_kwargs = dict(
        issue_date=date(2024, 6, 15),
        maturity_date=date(2031, 6, 15),
        face_value=100.0,
        coupon_rate=0.075,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        short_rate_volatility=0.18,
    )
    ex_sched = (OptionExercise(exercise_date=date(2028, 6, 15), strike_price=100.0),)
    straight_res = engine.price(TermSheet(bond_id="STRAIGHT-7Y", option_type=OptionType.NONE, **base_kwargs), settlement, compute_krds=True)
    callable_res = engine.price(TermSheet(bond_id="CALLABLE-7Y", option_type=OptionType.CALLABLE, call_schedule=ex_sched, **base_kwargs), settlement)
    puttable_res = engine.price(TermSheet(bond_id="PUTTABLE-7Y", option_type=OptionType.PUTTABLE, put_schedule=ex_sched, **base_kwargs), settlement)

    option_monotonicity_ok = (callable_res.clean_price <= straight_res.clean_price + 0.05) and (
        straight_res.clean_price <= puttable_res.clean_price + 0.05
    )

    # 3. Primary issuance & price elasticity of demand analysis
    issuance_bond = TermSheet(
        bond_id="YUBI-NCD-2031",
        issue_date=date(2026, 6, 15),
        maturity_date=date(2031, 6, 15),
        face_value=100.0,
        coupon_rate=0.0825,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        calendar_name="INDIA_NSE_CCIL",
    )
    cohorts = [
        InvestorCohort(name="Banks/QIB", max_allocation_capacity=600.0, reservation_yield=0.0810, yield_sensitivity=0.0025),
        InvestorCohort(name="MutualFunds/Insurers", max_allocation_capacity=450.0, reservation_yield=0.0835, yield_sensitivity=0.0030),
        InvestorCohort(name="HNI/Retail", max_allocation_capacity=200.0, reservation_yield=0.0865, yield_sensitivity=0.0045),
    ]
    elasticity_res = analyze_primary_issuance(issuance_bond, settlement, cohorts, issue_size=750.0)

    # Verify Marshallian |elasticity| == 1 at revenue-maximizing price
    pb_iss = prepare_bond(issuance_bond, settlement)
    mc_model = MultiCohortDemandModel(pb_iss, cohorts)
    _, e_d_at_rev_max, _ = mc_model.point_price_elasticity(elasticity_res.revenue_maximizing_price)

    # 4. Concurrent deterministic reproducibility test
    conc_sample = parity_portfolio[:40]
    def _worker(ts_item: TermSheet) -> float:
        return price_bond(ts_item, settlement, curve=boot_curve).clean_price

    seq_prices = [_worker(item) for item in conc_sample]
    with ThreadPoolExecutor(max_workers=4) as pool:
        par_prices = list(pool.map(_worker, conc_sample))
    concurrency_exact = all(a == b for a, b in zip(seq_prices, par_prices))

    # 5. Throughput & latency benchmarks (10,000 bonds)
    bench = run_throughput_benchmark(10_000, settlement_date=settlement)
    total_elapsed_s = time.perf_counter() - t_start

    return {
        "settlement_date": settlement.isoformat(),
        "curve_bootstrap_and_nss": {
            "pillars": int(boot_curve.tenors.size),
            "nss_fit_rmse_bps": round(nss_rmse_bps, 4),
            "nss_params": asdict(nss_curve.nss_params) if nss_curve.nss_params else None,
        },
        "invariant_verification": {
            "parity_portfolio_size": len(parity_portfolio),
            "max_relative_error_vs_decimal50": max_rel_err_price,
            "max_clean_accrued_identity_error": max_clean_accrued_identity_err,
            "max_ytm_roundtrip_error": max_abs_err_ytm,
            "option_monotonicity_verified": bool(option_monotonicity_ok),
            "callable_clean_price": round(callable_res.clean_price, 4),
            "straight_clean_price": round(straight_res.clean_price, 4),
            "puttable_clean_price": round(puttable_res.clean_price, 4),
            "concurrency_bit_identical": bool(concurrency_exact),
        },
        "elasticity_and_bookbuilding": {
            **asdict(elasticity_res),
            "elasticity_at_revenue_max_price": round(e_d_at_rev_max, 6),
        },
        "benchmarks_10k": bench,
        "total_pipeline_seconds": round(total_elapsed_s, 3),
    }
