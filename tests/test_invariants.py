"""Empirical invariant verification tests: identities, monotonicity, convexity, parity, options, concurrency."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pytest

from bond_engine.benchmarks.runner import build_reference_curve, generate_diverse_portfolio
from bond_engine.conventions.daycount import year_fraction
from bond_engine.core.types import (
    BusinessDayConvention,
    CompoundingConvention,
    DayCountConvention,
    Frequency,
    OptionExercise,
    OptionType,
    TermSheet,
)
from bond_engine.pricing.engine import (
    BondPricingEngine,
    prepare_bond,
    price_batch_vectorized,
    price_bond,
    solve_ytm,
    solve_z_spread,
)
from bond_engine.pricing.lattice import price_option_embedded_bond
from bond_engine.pricing.oracle import price_bond_decimal, solve_ytm_decimal
from bond_engine.schedules.generator import generate_schedule


def test_clean_plus_accrued_equals_dirty_across_portfolio() -> None:
    settlement = date(2026, 6, 15)
    curve, _, _ = build_reference_curve(settlement)
    portfolio = generate_diverse_portfolio(120, settlement_date=settlement, seed=101)
    for ts in portfolio:
        res = price_bond(ts, settlement, curve=curve)
        assert abs(res.dirty_price - (res.clean_price + res.accrued_interest)) < 1e-12


def test_par_bond_invariant_on_coupon_dates() -> None:
    for dc in (DayCountConvention.ACT_ACT_ICMA, DayCountConvention.THIRTY_360_US, DayCountConvention.THIRTY_E_360):
        for freq in (Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY):
            coupon = 0.0775
            ts = TermSheet(
                bond_id=f"PAR-{dc.value}-{freq.value}",
                issue_date=date(2025, 3, 15),
                maturity_date=date(2030, 3, 15),
                face_value=1000.0,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.UNADJUSTED,
                compounding=CompoundingConvention.STREET,
            )
            # On issue date and on exact coupon anniversary
            for settle in (date(2025, 3, 15), date(2026, 3, 15), date(2027, 3, 15)):
                res = price_bond(ts, settle, ytm=coupon)
                assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
                assert res.clean_price == pytest.approx(1000.0, abs=1e-10)
                assert res.dirty_price == pytest.approx(1000.0, abs=1e-10)

    # Also test weekend payment delay (2026-03-15 Sunday -> payment_date 2026-03-16 Monday)
    ts_delayed = TermSheet(
        bond_id="PAR-WEEKEND-DELAY",
        issue_date=date(2025, 3, 15),
        maturity_date=date(2030, 3, 15),
        face_value=1000.0,
        coupon_rate=0.0775,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    res_sun = price_bond(ts_delayed, date(2026, 3, 15), ytm=0.0775)
    assert res_sun.dirty_price > 1000.0
    assert abs(res_sun.dirty_price - (res_sun.clean_price + res_sun.accrued_interest)) < 1e-12


def test_day_count_additivity_and_antisymmetry() -> None:
    d1, d2, d3 = date(2023, 11, 17), date(2024, 2, 29), date(2025, 4, 10)
    for dc in (
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_E_360,
    ):
        assert year_fraction(d1, d2, dc) + year_fraction(d2, d3, dc) == pytest.approx(
            year_fraction(d1, d3, dc), abs=1e-14
        )
    for dc in DayCountConvention:
        assert year_fraction(d1, d3, dc) == pytest.approx(-year_fraction(d3, d1, dc), abs=1e-14)
        assert year_fraction(d2, d2, dc) == 0.0


def test_price_yield_monotonicity_and_strict_convexity() -> None:
    settlement = date(2026, 6, 15)
    ts = TermSheet(
        bond_id="CONVEX-10Y",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2035, 6, 15),
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    yield_grid = np.linspace(-0.01, 0.25, 25)
    prices = [price_bond(ts, settlement, ytm=float(y)) for y in yield_grid]

    # Strict monotonicity
    for i in range(len(prices) - 1):
        assert prices[i].dirty_price > prices[i + 1].dirty_price
        assert prices[i].modified_duration > 0.0
        assert prices[i].convexity > 0.0

    # Strict Jensen convexity: P((y1+y2)/2) < 0.5 * (P(y1) + P(y2))
    for i in range(0, len(yield_grid) - 2, 2):
        p_mid = prices[i + 1].dirty_price
        p_avg = 0.5 * (prices[i].dirty_price + prices[i + 2].dirty_price)
        assert p_mid < p_avg


def test_ytm_and_z_spread_roundtrip_inversion() -> None:
    settlement = date(2026, 6, 15)
    curve, _, _ = build_reference_curve(settlement)
    portfolio = generate_diverse_portfolio(80, settlement_date=settlement, seed=303)
    rng = np.random.default_rng(303)
    extreme_yields = np.concatenate([np.array([-0.02, 0.0, 0.45, 0.75]), rng.uniform(0.01, 0.30, 76)])

    for ts, y in zip(portfolio, extreme_yields):
        pb = prepare_bond(ts, settlement, curve=curve)
        p_res = price_bond(ts, settlement, ytm=float(y), curve=curve)
        y_solved = solve_ytm(pb, p_res.clean_price)
        assert abs(y_solved - float(y)) < 1e-11
        p_recheck = price_bond(ts, settlement, ytm=y_solved, curve=curve)
        assert abs(p_recheck.clean_price - p_res.clean_price) < 1e-10

        z_solved = solve_z_spread(pb, curve, p_res.clean_price)
        p_z = price_bond(ts, settlement, curve=curve, z_spread=z_solved)
        assert abs(p_z.clean_price - p_res.clean_price) < 1e-9


def test_vectorized_vs_decimal50_numerical_parity() -> None:
    settlement = date(2026, 6, 15)
    curve, _, _ = build_reference_curve(settlement)
    portfolio = generate_diverse_portfolio(150, settlement_date=settlement, seed=909)
    rng = np.random.default_rng(909)
    yields = rng.uniform(-0.01, 0.25, size=len(portfolio))

    engine = BondPricingEngine(curve=curve)
    prepared = engine.prepare_batch(portfolio, settlement)
    batch = engine.price_batch(prepared, yields=yields)

    for i, ts in enumerate(portfolio):
        sched = generate_schedule(ts, curve=curve)
        dec = price_bond_decimal(ts, settlement, float(yields[i]), schedule=sched)
        rel_dirty = abs(batch.dirty_prices[i] - float(dec.dirty_price)) / max(float(dec.dirty_price), 1e-12)
        rel_clean = abs(batch.clean_prices[i] - float(dec.clean_price)) / max(abs(float(dec.clean_price)), 1.0)
        rel_dur = abs(batch.modified_durations[i] - float(dec.modified_duration)) / max(
            float(dec.modified_duration), 1e-8
        )
        assert rel_dirty < 1e-11
        assert rel_clean < 1e-11
        assert rel_dur < 1e-10

    # Also verify Decimal YTM solver on a complex step-up bond
    step_ts = next(ts for ts in portfolio if ts.bond_type.value == "STEP_UP")
    dec_p = price_bond_decimal(step_ts, settlement, "0.08125", curve=curve)
    dec_y = solve_ytm_decimal(step_ts, settlement, dec_p.clean_price, curve=curve)
    assert abs(dec_y - dec_y.__class__("0.08125")) < dec_y.__class__("1e-24")


def test_embedded_option_price_bounds_and_negative_convexity() -> None:
    settlement = date(2026, 6, 15)
    curve, _, _ = build_reference_curve(settlement)
    ex = (OptionExercise(exercise_date=date(2028, 6, 15), strike_price=100.0),)

    # Deeply in-the-money high-coupon callable bond exhibits negative convexity
    base = dict(
        issue_date=date(2024, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=0.105,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        short_rate_volatility=0.20,
    )
    ts_call = TermSheet(bond_id="CALL-ITM", option_type=OptionType.CALLABLE, call_schedule=ex, **base)
    ts_put = TermSheet(bond_id="PUT-ITM", option_type=OptionType.PUTTABLE, put_schedule=ex, **base)

    lat_call = price_option_embedded_bond(ts_call, settlement, curve, steps_per_year=16)
    lat_put = price_option_embedded_bond(ts_put, settlement, curve, steps_per_year=16)

    assert lat_call.clean_price <= lat_call.option_free_clean_price + 1e-12
    assert lat_call.option_value <= 1e-12
    assert lat_put.clean_price >= lat_put.option_free_clean_price - 1e-12
    assert lat_put.option_value >= -1e-12
    assert lat_call.clean_price < lat_put.clean_price
    assert lat_call.effective_convexity < 0.0


def test_concurrent_thread_determinism() -> None:
    settlement = date(2026, 6, 15)
    curve, _, _ = build_reference_curve(settlement)
    portfolio = generate_diverse_portfolio(60, settlement_date=settlement, seed=555)

    def _run_one(ts: TermSheet) -> tuple[float, float, float]:
        r = price_bond(ts, settlement, curve=curve)
        return (r.clean_price, r.dirty_price, r.modified_duration)

    seq = [_run_one(ts) for ts in portfolio]
    with ThreadPoolExecutor(max_workers=6) as pool:
        par = list(pool.map(_run_one, portfolio))
    assert seq == par

    # Repeated batch SIMD runs are bit-identical
    prepared = [prepare_bond(ts, settlement, curve=curve) for ts in portfolio]
    b1 = price_batch_vectorized(prepared, curve=curve)
    b2 = price_batch_vectorized(prepared, curve=curve)
    assert b1.clean_prices == b2.clean_prices
    assert b1.dv01s == b2.dv01s
