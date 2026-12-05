"""Tests for yield curve bootstrapping, KRD decomposition, NSS fitting, and price elasticity."""

from datetime import date

import numpy as np
import pytest

from bond_engine.core.types import DayCountConvention, Frequency, InvestorCohort, TermSheet
from bond_engine.elasticity.demand import (
    IsoelasticDemandModel,
    MultiCohortDemandModel,
    OrderBid,
    OrderbookDemandModel,
    analyze_primary_issuance,
    liquidity_price_impact_pct,
)
from bond_engine.market.curves import (
    ParInstrument,
    bootstrap_par_curve,
    fit_nelson_siegel_svensson,
)
from bond_engine.pricing.engine import prepare_bond, price_bond


def test_par_curve_bootstrap_reprices_inputs_exactly() -> None:
    ref = date(2026, 6, 15)
    quotes = [
        ParInstrument(0.25, 0.062, is_deposit=True),
        ParInstrument(0.50, 0.064, is_deposit=True),
        ParInstrument(1.00, 0.066, is_deposit=True),
        ParInstrument(2.00, 0.068, frequency=2),
        ParInstrument(5.00, 0.071, frequency=2),
        ParInstrument(10.0, 0.073, frequency=2),
        ParInstrument(30.0, 0.075, frequency=2),
    ]
    curve = bootstrap_par_curve(ref, quotes)
    assert curve.discount_factors(0.0) == pytest.approx(1.0, abs=1e-15)

    for q in quotes:
        if q.is_deposit:
            implied = (1.0 / curve.discount_factors(q.tenor_years) - 1.0) / q.tenor_years
            assert implied == pytest.approx(q.rate, abs=1e-12)
        else:
            dt = 1.0 / q.frequency
            n = int(round(q.tenor_years * q.frequency))
            times = np.arange(1, n + 1, dtype=np.float64) * dt
            dfs = curve.discount_factors(times)
            par_pv = float(np.sum((q.rate * dt) * dfs) + dfs[-1])
            assert par_pv == pytest.approx(1.0, abs=1e-11)


def test_nss_fitting_and_krd_sum_invariant() -> None:
    ref = date(2026, 6, 15)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    # Inverted/humped curve stress shape
    obs_zeros = np.array([0.078, 0.077, 0.075, 0.072, 0.070, 0.069, 0.070, 0.071, 0.073, 0.0735])
    nss = fit_nelson_siegel_svensson(ref, tenors, obs_zeros)
    rmse_bps = float(np.sqrt(np.mean((nss.zero_rates(tenors) - obs_zeros) ** 2)) * 1e4)
    assert rmse_bps < 5.0

    ts = TermSheet(
        bond_id="KRD-10Y",
        issue_date=date(2026, 6, 15),
        maturity_date=date(2036, 6, 15),
        coupon_rate=0.075,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_bond(ts, ref, curve=nss, compute_krds=True)
    assert res.key_rate_durations is not None
    assert res.effective_duration is not None
    krd_sum = sum(res.key_rate_durations.values())
    assert krd_sum == pytest.approx(res.effective_duration, rel=0.02)


def test_price_elasticity_invariants_and_bookbuilding_clearing() -> None:
    iso = IsoelasticDemandModel(scale=1e6, elasticity=-2.5)
    assert iso.point_price_elasticity(98.5) == -2.5
    p_iso = iso.clearing_price(50.0)
    assert iso.demand(p_iso) == pytest.approx(50.0, rel=1e-12)

    settlement = date(2026, 6, 15)
    bond = TermSheet(
        bond_id="ELAST-5Y",
        issue_date=date(2026, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    cohorts = [
        InvestorCohort(name="QIB", max_allocation_capacity=500.0, reservation_yield=0.078, yield_sensitivity=0.002),
        InvestorCohort(name="MF", max_allocation_capacity=400.0, reservation_yield=0.081, yield_sensitivity=0.003),
        InvestorCohort(name="Retail", max_allocation_capacity=200.0, reservation_yield=0.085, yield_sensitivity=0.004),
    ]
    pb = prepare_bond(bond, settlement)
    model = MultiCohortDemandModel(pb, cohorts)

    # Verify analytical elasticity matches central finite difference
    p0 = 99.5
    _, e_d_ana, _ = model.point_price_elasticity(p0)
    h = 1e-4
    q_up = model.demand_at_price(p0 + h)
    q_dn = model.demand_at_price(p0 - h)
    q_0 = model.demand_at_price(p0)
    e_d_fd = (p0 / q_0) * ((q_up - q_dn) / (2.0 * h))
    assert e_d_ana < 0.0
    assert e_d_ana == pytest.approx(e_d_fd, rel=1e-6)

    # Clearing price strictly decreases as issuance size increases
    res_small = analyze_primary_issuance(bond, settlement, cohorts, issue_size=400.0)
    res_large = analyze_primary_issuance(bond, settlement, cohorts, issue_size=850.0)
    assert res_small.clearing_price > res_large.clearing_price
    assert res_small.clearing_yield < res_large.clearing_yield
    assert res_small.demand_at_clearing == pytest.approx(400.0, rel=1e-7)
    assert res_large.demand_at_clearing == pytest.approx(850.0, rel=1e-7)

    # Marshallian revenue maximization: |e_d(P_rev)| == 1.0
    _, e_d_rev, _ = model.point_price_elasticity(res_small.revenue_maximizing_price)
    assert e_d_rev == pytest.approx(-1.0, abs=1e-5)

    # Secondary liquidity haircut is strictly negative for positive block size
    assert liquidity_price_impact_pct(100.0, 500.0, -2.5) < 0.0
    assert liquidity_price_impact_pct(0.0, 500.0, -2.5) == 0.0


def test_orderbook_pro_rata_conservation() -> None:
    bids = [
        OrderBid("B1", 101.0, 200.0),
        OrderBid("B2", 100.2, 300.0),
        OrderBid("B3", 100.2, 300.0),
        OrderBid("B4", 99.5, 400.0),
    ]
    ob = OrderbookDemandModel(bids)
    assert ob.clearing_price(500.0) == pytest.approx(100.2)
    allocs = ob.allocate_pro_rata(500.0)
    assert allocs["B1"] == pytest.approx(200.0)
    assert allocs["B2"] == pytest.approx(150.0)
    assert allocs["B3"] == pytest.approx(150.0)
    assert allocs["B4"] == pytest.approx(0.0)
    assert sum(allocs.values()) == pytest.approx(500.0)
