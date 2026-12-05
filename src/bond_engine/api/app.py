"""FastAPI REST API and minimal interactive HTML/SVG desk inspector UI."""

from __future__ import annotations

from datetime import date
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import numpy as np
from pydantic import BaseModel, Field

from bond_engine.core.types import InvestorCohort, TermSheet
from bond_engine.elasticity.demand import analyze_primary_issuance
from bond_engine.pricing.engine import prepare_bond, price_batch_vectorized, price_bond


class PriceRequest(BaseModel):
    """Single-bond pricing request."""

    term_sheet: TermSheet
    settlement_date: date
    ytm: Optional[float] = None
    clean_price: Optional[float] = None


class BatchPriceRequest(BaseModel):
    """Vectorized batch valuation request."""

    settlement_date: date
    term_sheets: list[TermSheet] = Field(min_length=1)
    yields: list[float] = Field(min_length=1)


class ElasticityRequest(BaseModel):
    """Primary issuance bookbuilding & price elasticity request."""

    term_sheet: TermSheet
    settlement_date: date
    issue_size: float = Field(gt=0.0)
    cohorts: list[InvestorCohort] = Field(min_length=1)
    daily_market_depth: float = Field(default=500.0, gt=0.0)


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Yubi High-Precision Bond Pricing & Elasticity Desk</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 920px; color: #0f172a; background: #f8fafc; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
    h1 { font-size: 1.4rem; margin-top: 0; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: .75rem; }
    label { font-size: .8rem; color: #475569; display: block; }
    input, select { width: 100%; padding: .45rem; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; }
    button { background: #2563eb; color: #fff; border: 0; padding: .6rem 1.1rem; border-radius: 6px; cursor: pointer; font-weight: 600; margin-top: .75rem; }
    pre { background: #0f172a; color: #e2e8f0; padding: 1rem; border-radius: 8px; overflow-x: auto; font-size: .85rem; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Yubi Bond Pricing &amp; Elasticity Desk Inspector</h1>
    <div class="grid">
      <div><label>Bond ID</label><input id="bond_id" value="YUBI-CORP-2031"></div>
      <div><label>Issue Date</label><input id="issue_date" value="2025-06-15"></div>
      <div><label>Maturity Date</label><input id="maturity_date" value="2031-06-15"></div>
      <div><label>Settlement Date</label><input id="settlement_date" value="2026-06-15"></div>
      <div><label>Coupon Rate (decimal)</label><input id="coupon_rate" type="number" step="0.001" value="0.0825"></div>
      <div><label>Target YTM (decimal)</label><input id="ytm" type="number" step="0.001" value="0.0790"></div>
    </div>
    <button onclick="runPrice()">Price Bond</button>
  </div>
  <div class="card">
    <strong>Valuation &amp; Risk Output</strong>
    <pre id="out">Click "Price Bond" to evaluate via /price</pre>
  </div>
  <script>
    async function runPrice() {
      const payload = {
        settlement_date: document.getElementById('settlement_date').value,
        ytm: parseFloat(document.getElementById('ytm').value),
        term_sheet: {
          bond_id: document.getElementById('bond_id').value,
          issue_date: document.getElementById('issue_date').value,
          maturity_date: document.getElementById('maturity_date').value,
          coupon_rate: parseFloat(document.getElementById('coupon_rate').value),
          frequency: 2,
          day_count: "ACT/ACT_ICMA"
        }
      };
      const res = await fetch('/price', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
      document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
    }
  </script>
</body>
</html>
"""


def create_app() -> FastAPI:
    """Create and configure the FastAPI Bond Pricing Engine application."""
    application = FastAPI(
        title="Yubi High-Precision Bond Pricing Engine",
        version="1.0.0",
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "engine": "yubi-bond-engine", "version": "1.0.0"}

    @application.get("/", response_class=HTMLResponse)
    def inspector_ui() -> str:
        return _DASHBOARD_HTML

    @application.post("/price")
    def price_single_endpoint(req: PriceRequest) -> dict[str, object]:
        try:
            res = price_bond(
                req.term_sheet,
                req.settlement_date,
                ytm=req.ytm,
                clean_price=req.clean_price,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "bond_id": res.bond_id,
            "settlement_date": res.settlement_date.isoformat(),
            "clean_price": res.clean_price,
            "dirty_price": res.dirty_price,
            "accrued_interest": res.accrued_interest,
            "ytm": res.ytm,
            "macaulay_duration": res.macaulay_duration,
            "modified_duration": res.modified_duration,
            "convexity": res.convexity,
            "dv01": res.dv01,
        }

    @application.post("/price/batch")
    def price_batch_endpoint(req: BatchPriceRequest) -> dict[str, object]:
        if len(req.term_sheets) != len(req.yields):
            raise HTTPException(status_code=400, detail="term_sheets and yields must have equal length")
        try:
            prepared = [prepare_bond(ts, req.settlement_date) for ts in req.term_sheets]
            batch = price_batch_vectorized(prepared, yields=np.asarray(req.yields, dtype=np.float64))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "count": len(batch.bond_ids),
            "elapsed_ms": batch.elapsed_ms,
            "bond_ids": batch.bond_ids,
            "clean_prices": batch.clean_prices,
            "dirty_prices": batch.dirty_prices,
            "accrued_interests": batch.accrued_interests,
            "modified_durations": batch.modified_durations,
            "convexities": batch.convexities,
            "dv01s": batch.dv01s,
        }

    @application.post("/elasticity/clear")
    def elasticity_endpoint(req: ElasticityRequest) -> dict[str, object]:
        try:
            res = analyze_primary_issuance(
                req.term_sheet,
                req.settlement_date,
                req.cohorts,
                req.issue_size,
                daily_market_depth=req.daily_market_depth,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "issue_size": res.issue_size,
            "clearing_price": res.clearing_price,
            "clearing_yield": res.clearing_yield,
            "demand_at_clearing": res.demand_at_clearing,
            "oversubscription_ratio": res.oversubscription_ratio,
            "point_price_elasticity": res.point_price_elasticity,
            "point_yield_elasticity": res.point_yield_elasticity,
            "revenue_maximizing_price": res.revenue_maximizing_price,
            "max_unconstrained_revenue": res.max_unconstrained_revenue,
            "liquidity_haircut_pct": res.liquidity_haircut_pct,
        }

    return application


app = create_app()
