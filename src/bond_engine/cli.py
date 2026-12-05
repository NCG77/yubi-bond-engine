"""CLI entry point for end-to-end valuation, benchmarking, and API serving."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import click
import uvicorn

from bond_engine.benchmarks.runner import (
    run_end_to_end_evaluation,
    run_throughput_benchmark,
)


@click.group()
def cli() -> None:
    """Yubi High-Precision Bond Pricing Engine CLI."""


@cli.command("run")
@click.option(
    "--output",
    default="artifacts/evaluation_report.json",
    show_default=True,
    help="Path to write JSON evaluation report.",
)
def run_cmd(output: str) -> None:
    """Execute end-to-end curve bootstrap, invariant checks, elasticity clearing, and 10k benchmark."""
    report = run_end_to_end_evaluation()
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    inv = report["invariant_verification"]
    el = report["elasticity_and_bookbuilding"]
    bm = report["benchmarks_10k"]
    cv = report["curve_bootstrap_and_nss"]

    click.echo("=" * 72)
    click.echo("YUBI HIGH-PRECISION BOND PRICING ENGINE :: END-TO-END EVALUATION")
    click.echo("=" * 72)
    click.echo(f"Settlement Date          : {report['settlement_date']}")
    click.echo(f"Curve Bootstrapped       : {cv['pillars']} pillars | NSS RMSE = {cv['nss_fit_rmse_bps']} bps")
    click.echo(f"Parity vs Decimal-50     : max rel err = {inv['max_relative_error_vs_decimal50']:.3e} ({inv['parity_portfolio_size']} bonds)")
    click.echo(f"Clean+Accrued=Dirty Err  : {inv['max_clean_accrued_identity_error']:.3e}")
    click.echo(f"YTM Round-Trip Max Err   : {inv['max_ytm_roundtrip_error']:.3e}")
    click.echo(
        f"Option Bounds Verified   : {inv['option_monotonicity_verified']} "
        f"(Call={inv['callable_clean_price']} <= Straight={inv['straight_clean_price']} <= Put={inv['puttable_clean_price']})"
    )
    click.echo(f"Concurrency Determinism  : {inv['concurrency_bit_identical']}")
    click.echo("-" * 72)
    click.echo(
        f"Primary Issuance Clearing: Size={el['issue_size']:.1f} | ClearPx={el['clearing_price']:.4f} "
        f"| ClearYTM={el['clearing_yield']*100:.4f}% | e_d={el['point_price_elasticity']:.4f}"
    )
    click.echo(
        f"Revenue-Max Verification : P_rev={el['revenue_maximizing_price']:.4f} "
        f"| e_d(P_rev)={el['elasticity_at_revenue_max_price']:.6f} (target -1.0)"
    )
    click.echo("-" * 72)
    click.echo(
        f"10k Batch (Yield SIMD)   : {bm['vectorized_yield_batch_ms']:.3f} ms "
        f"({bm['vectorized_yield_throughput_bonds_per_sec']:,.1f} bonds/s | {bm['total_cashflows']:,} CFs)"
    )
    click.echo(
        f"10k Batch (Curve SIMD)   : {bm['vectorized_curve_batch_ms']:.3f} ms "
        f"({bm['vectorized_curve_throughput_bonds_per_sec']:,.1f} bonds/s)"
    )
    click.echo(
        f"Scalar Full Latency      : p50={bm['scalar_full_price_p50_us']:.1f} us | "
        f"p95={bm['scalar_full_price_p95_us']:.1f} us | p99={bm['scalar_full_price_p99_us']:.1f} us"
    )
    click.echo(f"Total Pipeline Runtime   : {report['total_pipeline_seconds']} s")
    click.echo(f"JSON Report Saved        : {out_path.as_posix()}")
    click.echo("=" * 72)


@cli.command("bench")
@click.option("--bonds", default=50_000, show_default=True, type=int, help="Number of heterogeneous bonds to benchmark.")
def bench_cmd(bonds: int) -> None:
    """Run high-volume throughput and latency scaling benchmark."""
    res = run_throughput_benchmark(n_bonds=bonds)
    click.echo(json.dumps(res, indent=2))


@cli.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
def serve_cmd(host: str, port: int) -> None:
    """Launch the FastAPI valuation & elasticity inspector service."""
    uvicorn.run("bond_engine.api.app:app", host=host, port=port, reload=False)


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    cli.main(args=argv if argv is not None else sys.argv[1:], standalone_mode=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
