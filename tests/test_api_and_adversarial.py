"""Adversarial edge-case tests and FastAPI REST/UI endpoint verification."""

from datetime import date

import anyio
import httpx
import pytest

from bond_engine.api.app import app
from bond_engine.core.types import DayCountConvention, Frequency, TermSheet
from bond_engine.pricing.engine import prepare_bond, price_bond, solve_ytm


def test_adversarial_settlement_and_extreme_tenor_edge_cases() -> None:
    ts = TermSheet(
        bond_id="ADV-LEAP-1D",
        issue_date=date(2024, 2, 29),
        maturity_date=date(2024, 3, 1),
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ISDA,
    )
    # When-issued (before issue date) -> 0 accrued, positive discounted price
    wi = price_bond(ts, date(2024, 2, 20), ytm=0.05)
    assert wi.accrued_interest == 0.0
    assert wi.dirty_price > 0.0

    # At maturity date -> 0 remaining future cashflows -> 0 clean/dirty price
    expired = price_bond(ts, date(2024, 3, 1), ytm=0.05)
    assert expired.dirty_price == 0.0
    assert expired.clean_price == 0.0
    assert expired.ytm is None

    # Solving YTM on expired bond raises clear ValueError
    pb_exp = prepare_bond(ts, date(2024, 3, 1))
    with pytest.raises(ValueError, match="no future cash flows"):
        solve_ytm(pb_exp, 100.0)


def test_adversarial_term_sheet_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(Exception):
        TermSheet(
            bond_id="BAD-DATES",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2026, 6, 15),
            coupon_rate=0.05,
        )
    with pytest.raises(Exception):
        TermSheet(
            bond_id="BAD-ZERO-COUPON",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2028, 6, 15),
            coupon_rate=0.05,
            frequency=Frequency.ZERO,
        )
    with pytest.raises(Exception):
        TermSheet(
            bond_id="BAD-FLOAT-BOUNDS",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2028, 6, 15),
            coupon_rate=0.05,
            floating_floor=0.10,
            floating_cap=0.05,
        )


def test_fastapi_endpoints_and_inspector_ui() -> None:
    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            ui = await client.get("/")
            assert ui.status_code == 200
            assert "Yubi Bond Pricing" in ui.text

            ts_payload = {
                "bond_id": "API-BOND-1",
                "issue_date": "2025-06-15",
                "maturity_date": "2030-06-15",
                "coupon_rate": 0.08,
                "frequency": 2,
                "day_count": "ACT/ACT_ICMA",
            }
            p_res = await client.post(
                "/price",
                json={"term_sheet": ts_payload, "settlement_date": "2026-06-15", "ytm": 0.08},
            )
            assert p_res.status_code == 200
            assert p_res.json()["clean_price"] == pytest.approx(100.0, abs=1e-9)

            b_res = await client.post(
                "/price/batch",
                json={
                    "settlement_date": "2026-06-15",
                    "term_sheets": [ts_payload, ts_payload],
                    "yields": [0.08, 0.09],
                },
            )
            assert b_res.status_code == 200
            data = b_res.json()
            assert data["count"] == 2
            assert data["clean_prices"][0] > data["clean_prices"][1]

            el_res = await client.post(
                "/elasticity/clear",
                json={
                    "term_sheet": ts_payload,
                    "settlement_date": "2026-06-15",
                    "issue_size": 500.0,
                    "cohorts": [
                        {
                            "name": "QIB",
                            "max_allocation_capacity": 800.0,
                            "reservation_yield": 0.08,
                            "yield_sensitivity": 0.002,
                        }
                    ],
                },
            )
            assert el_res.status_code == 200
            assert el_res.json()["point_price_elasticity"] < 0.0

    anyio.run(_exercise)
