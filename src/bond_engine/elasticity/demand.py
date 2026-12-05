"""Fixed-income price elasticity of demand, bookbuilding clearing, and liquidity haircuts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit

from bond_engine.core.types import (
    ElasticityAnalysisResult,
    InvestorCohort,
    TermSheet,
)
from bond_engine.pricing.engine import (
    PreparedBond,
    _eval_prepared_at_yield,
    prepare_bond,
    solve_ytm,
)


@dataclass(frozen=True)
class OrderBid:
    """Single limit bid in a primary or secondary fixed-income orderbook."""

    bidder_id: str
    limit_clean_price: float
    quantity: float


class IsoelasticDemandModel:
    """Constant-elasticity demand curve Q(P) = scale * P^elasticity (elasticity < 0)."""

    def __init__(self, scale: float, elasticity: float) -> None:
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        if elasticity >= 0.0:
            raise ValueError("elasticity must be strictly negative for downward-sloping demand")
        self.scale = scale
        self.elasticity = elasticity

    def demand(self, clean_price: float) -> float:
        if clean_price <= 0.0:
            raise ValueError("clean_price must be positive")
        return float(self.scale * (clean_price ** self.elasticity))

    def point_price_elasticity(self, clean_price: float) -> float:
        _ = clean_price
        return self.elasticity

    def clearing_price(self, issue_size: float) -> float:
        if issue_size <= 0.0:
            raise ValueError("issue_size must be positive")
        return float((issue_size / self.scale) ** (1.0 / self.elasticity))


class OrderbookDemandModel:
    """Cumulative step/piecewise-interpolated orderbook demand from discrete investor bids."""

    def __init__(self, bids: Sequence[OrderBid]) -> None:
        if not bids:
            raise ValueError("Orderbook requires at least one bid")
        for b in bids:
            if b.limit_clean_price <= 0.0 or b.quantity <= 0.0:
                raise ValueError("Bid price and quantity must be positive")
        # Sort descending by price for cumulative demand above cutoff price
        self._sorted = sorted(bids, key=lambda b: b.limit_clean_price, reverse=True)
        self._prices = np.array([b.limit_clean_price for b in self._sorted], dtype=np.float64)
        self._cum_qty = np.cumsum([b.quantity for b in self._sorted], dtype=np.float64)

    def demand(self, clean_price: float) -> float:
        """Total subscribed quantity with limit_clean_price >= clean_price."""
        mask = self._prices >= clean_price
        return float(self._cum_qty[mask][-1]) if np.any(mask) else 0.0

    def clearing_price(self, issue_size: float) -> float:
        """Marginal clearing clean price where cumulative demand >= issue_size."""
        if issue_size <= 0.0:
            raise ValueError("issue_size must be positive")
        idx = int(np.searchsorted(self._cum_qty, issue_size, side="left"))
        if idx >= self._prices.size:
            return float(self._prices[-1])
        return float(self._prices[idx])

    def allocate_pro_rata(self, issue_size: float) -> dict[str, float]:
        """Allocate issue_size across bids at or above clearing price with pro-rata tie-breaking."""
        p_clear = self.clearing_price(issue_size)
        strict_above = [b for b in self._sorted if b.limit_clean_price > p_clear]
        at_margin = [b for b in self._sorted if b.limit_clean_price == p_clear]

        allocations: dict[str, float] = {b.bidder_id: 0.0 for b in self._sorted}
        filled = 0.0
        for b in strict_above:
            take = min(b.quantity, max(0.0, issue_size - filled))
            allocations[b.bidder_id] += take
            filled += take

        remaining = max(0.0, issue_size - filled)
        margin_total = sum(b.quantity for b in at_margin)
        if remaining > 0.0 and margin_total > 0.0:
            ratio = min(1.0, remaining / margin_total)
            for b in at_margin:
                allocations[b.bidder_id] += b.quantity * ratio
        return allocations


class MultiCohortDemandModel:
    """Smooth multi-cohort reservation-yield demand model coupled to exact bond YTM."""

    def __init__(self, prepared_bond: PreparedBond, cohorts: Sequence[InvestorCohort]) -> None:
        if not cohorts:
            raise ValueError("At least one InvestorCohort is required")
        self.prepared_bond = prepared_bond
        self.cohorts = tuple(cohorts)
        self.total_capacity = sum(c.max_allocation_capacity for c in self.cohorts)

    def demand_at_yield(self, ytm: float) -> float:
        """Aggregate investor demand Q(y) across all cohorts at annualized YTM y."""
        total = 0.0
        for c in self.cohorts:
            z = (ytm - c.reservation_yield) / c.yield_sensitivity
            total += c.max_allocation_capacity * float(expit(z))
        return total

    def dq_dy_at_yield(self, ytm: float) -> float:
        """Exact analytical derivative dQ/dy > 0."""
        deriv = 0.0
        for c in self.cohorts:
            z = (ytm - c.reservation_yield) / c.yield_sensitivity
            p = float(expit(z))
            deriv += (c.max_allocation_capacity / c.yield_sensitivity) * p * (1.0 - p)
        return deriv

    def demand_at_price(self, clean_price: float) -> float:
        """Evaluate aggregate demand Q(P) by inverting P -> YTM(P) exactly."""
        ytm = solve_ytm(self.prepared_bond, clean_price)
        return self.demand_at_yield(ytm)

    def point_price_elasticity(self, clean_price: float) -> tuple[float, float, float]:
        """Return (ytm, price_elasticity e_d < 0, yield_semi_elasticity e_y > 0) at clean_price."""
        ytm = solve_ytm(self.prepared_bond, clean_price)
        dirty, _, mod_dur, _ = _eval_prepared_at_yield(self.prepared_bond, ytm)
        q = self.demand_at_yield(ytm)
        if q <= 1e-15 or mod_dur <= 1e-15 or dirty <= 1e-15:
            return ytm, 0.0, 0.0
        dq_dy = self.dq_dy_at_yield(ytm)
        dy_dp = -1.0 / (mod_dur * dirty)
        dq_dp = dq_dy * dy_dp
        e_d = (clean_price / q) * dq_dp
        e_y = dq_dy / q
        return ytm, e_d, e_y

    def solve_clearing_yield_and_price(
        self,
        issue_size: float,
        *,
        min_yield: float = -0.02,
        max_yield: float = 0.60,
    ) -> tuple[float, float]:
        """Find (clearing_yield, clearing_clean_price) solving Q(y*) = issue_size."""
        if issue_size <= 0.0:
            raise ValueError("issue_size must be positive")
        if issue_size >= self.total_capacity * 0.999999:
            y_hi = max_yield
            dirty_hi, _, _, _ = _eval_prepared_at_yield(self.prepared_bond, y_hi)
            return y_hi, dirty_hi - self.prepared_bond.accrued_interest

        def residual(y: float) -> float:
            return self.demand_at_yield(y) - issue_size

        lo, hi = min_yield, max_yield
        while residual(lo) > 0.0 and lo > -0.25:
            lo -= 0.05
        while residual(hi) < 0.0 and hi < 1.50:
            hi += 0.10

        if residual(lo) > 0.0:
            y_star = lo
        elif residual(hi) < 0.0:
            y_star = hi
        else:
            y_star = float(brentq(residual, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=100))

        dirty, _, _, _ = _eval_prepared_at_yield(self.prepared_bond, y_star)
        return y_star, dirty - self.prepared_bond.accrued_interest

    def solve_revenue_maximizing_price(
        self,
        *,
        min_clean_price: float = 50.0,
        max_clean_price: float = 150.0,
    ) -> tuple[float, float]:
        """Solve P_rev maximizing unconstrained proceeds P * Q(P), where |e_d(P_rev)| == 1."""
        lo = max(min_clean_price, 1.0)
        hi = max(max_clean_price, lo + 10.0)

        def neg_revenue(p: float) -> float:
            return -p * self.demand_at_price(p)

        res = minimize_scalar(neg_revenue, bounds=(lo, hi), method="bounded", options={"xatol": 1e-8})
        p_opt = float(res.x)
        rev_opt = p_opt * self.demand_at_price(p_opt)
        return p_opt, rev_opt


def liquidity_price_impact_pct(
    trade_size: float,
    baseline_depth: float,
    price_elasticity: float,
) -> float:
    """Compute secondary-market liquidity haircut (%) for executing trade_size against depth."""
    if trade_size <= 0.0:
        return 0.0
    if baseline_depth <= 0.0:
        raise ValueError("baseline_depth must be positive")
    if price_elasticity >= 0.0:
        raise ValueError("price_elasticity must be strictly negative")
    rel_price = (1.0 + trade_size / baseline_depth) ** (1.0 / price_elasticity)
    return (rel_price - 1.0) * 100.0


def analyze_primary_issuance(
    term_sheet: TermSheet,
    settlement_date: date,
    cohorts: Sequence[InvestorCohort],
    issue_size: float,
    *,
    secondary_block_size: Optional[float] = None,
    daily_market_depth: float = 500.0,
) -> ElasticityAnalysisResult:
    """Run end-to-end primary clearing, point elasticity, and proceeds optimization."""
    pb = prepare_bond(term_sheet, settlement_date)
    model = MultiCohortDemandModel(pb, cohorts)
    y_clear, p_clear = model.solve_clearing_yield_and_price(issue_size)
    q_clear = model.demand_at_yield(y_clear)
    _, e_d, e_y = model.point_price_elasticity(p_clear)
    p_rev, max_rev = model.solve_revenue_maximizing_price(
        min_clean_price=max(20.0, p_clear * 0.5),
        max_clean_price=max(140.0, p_clear * 1.5),
    )
    block = secondary_block_size if secondary_block_size is not None else issue_size * 0.10
    haircut = liquidity_price_impact_pct(block, daily_market_depth, min(e_d, -0.25))

    return ElasticityAnalysisResult(
        issue_size=issue_size,
        clearing_price=p_clear,
        clearing_yield=y_clear,
        demand_at_clearing=q_clear,
        oversubscription_ratio=q_clear / issue_size,
        point_price_elasticity=e_d,
        point_yield_elasticity=e_y,
        revenue_maximizing_price=p_rev,
        max_unconstrained_revenue=max_rev,
        liquidity_haircut_pct=haircut,
    )
