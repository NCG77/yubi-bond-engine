"""Day-count convention calculators in both float64 and 50-digit Decimal."""

from bond_engine.conventions.daycount import (
    year_fraction,
    year_fraction_decimal,
)

__all__ = ["year_fraction", "year_fraction_decimal"]
