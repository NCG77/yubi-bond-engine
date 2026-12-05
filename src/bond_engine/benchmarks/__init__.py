"""Deterministic stress-portfolio generators and quantitative benchmark runners."""

from bond_engine.benchmarks.runner import (
    build_reference_curve,
    generate_diverse_portfolio,
    run_end_to_end_evaluation,
    run_throughput_benchmark,
)

__all__ = [
    "build_reference_curve",
    "generate_diverse_portfolio",
    "run_end_to_end_evaluation",
    "run_throughput_benchmark",
]
