"""Domain models, enumerations, and financial contract specifications."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
import math
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DayCountConvention(str, Enum):
    """Standard fixed-income day-count conventions (ISDA 2006 / ICMA)."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    """Business-day date rolling conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Frequency(int, Enum):
    """Coupon payment frequency per annum."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months_per_period(self) -> int:
        """Return number of months between regular coupon dates."""
        if self is Frequency.ZERO:
            return 0
        return 12 // self.value


class StubType(str, Enum):
    """Irregular coupon stub placement rules."""

    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class BondType(str, Enum):
    """Supported fixed-income instrument structures."""

    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    FLOATING = "FLOATING"
    AMORTIZING = "AMORTIZING"


class CompoundingConvention(str, Enum):
    """Yield discounting conventions."""

    STREET = "STREET"
    EXACT_DCF = "EXACT_DCF"
    ANNUAL_XIRR = "ANNUAL_XIRR"
    CONTINUOUS = "CONTINUOUS"


class OptionType(str, Enum):
    """Embedded call/put option structures."""

    NONE = "NONE"
    CALLABLE = "CALLABLE"
    PUTTABLE = "PUTTABLE"
    CALLABLE_PUTTABLE = "CALLABLE_PUTTABLE"


class InterpolationMethod(str, Enum):
    """Yield curve interpolation and fitting methods."""

    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"
    CUBIC_SPLINE_ZERO = "CUBIC_SPLINE_ZERO"
    NELSON_SIEGEL_SVENSSON = "NELSON_SIEGEL_SVENSSON"


class OptionExercise(BaseModel):
    """Single exercise date and clean strike price (per 100 face value)."""

    model_config = ConfigDict(frozen=True)

    exercise_date: date
    strike_price: float = Field(gt=0.0, description="Clean strike per 100 par")


class TermSheet(BaseModel):
    """Immutable fixed-income bond term sheet specification."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(min_length=1, max_length=64)
    issue_date: date
    maturity_date: date
    face_value: float = Field(default=100.0, gt=0.0)
    redemption_price: float = Field(default=100.0, gt=0.0, description="Redemption per 100 par")
    coupon_rate: float = Field(default=0.0, ge=-0.05, le=2.0, description="Annual decimal coupon")
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_name: str = Field(default="WEEKEND_ONLY")
    adjust_accrual_dates: bool = Field(default=False)
    eom_rule: bool = Field(default=True)
    stub_type: StubType = StubType.SHORT_FRONT
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None
    bond_type: BondType = BondType.FIXED
    compounding: CompoundingConvention = CompoundingConvention.STREET

    # Complex term-sheet extensions
    step_schedule: tuple[tuple[date, float], ...] = Field(
        default=(),
        description="Sorted (effective_date, annual_coupon_rate) pairs for STEP_UP bonds",
    )
    floating_spread: float = Field(default=0.0, ge=-0.2, le=0.5)
    floating_floor: Optional[float] = Field(default=None, ge=-0.05, le=1.0)
    floating_cap: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    amortization_schedule: tuple[tuple[date, float], ...] = Field(
        default=(),
        description="Explicit (payment_date, principal_fraction_repaid) pairs summing to <= 1.0",
    )
    equal_amortization_periods: int = Field(
        default=0,
        ge=0,
        description="If > 0 and AMORTIZING without explicit schedule, repay 1/N principal per period",
    )

    # Embedded options
    option_type: OptionType = OptionType.NONE
    call_schedule: tuple[OptionExercise, ...] = Field(default=())
    put_schedule: tuple[OptionExercise, ...] = Field(default=())
    short_rate_volatility: float = Field(default=0.15, ge=0.0, le=1.5)

    @field_validator("face_value", "redemption_price", "coupon_rate", "floating_spread", "short_rate_volatility")
    @classmethod
    def _ensure_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric term-sheet fields must be finite")
        return value

    @model_validator(mode="after")
    def _validate_consistency(self) -> "TermSheet":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.bond_type is BondType.ZERO_COUPON and self.frequency is not Frequency.ZERO:
            object.__setattr__(self, "frequency", Frequency.ZERO)
        if self.frequency is Frequency.ZERO and self.coupon_rate != 0.0:
            raise ValueError("Zero-frequency bonds must have coupon_rate == 0.0")
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (issue_date, maturity_date]")
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError("penultimate_coupon_date must lie in [issue_date, maturity_date)")
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.penultimate_coupon_date < self.first_coupon_date
        ):
            raise ValueError("penultimate_coupon_date cannot precede first_coupon_date")
        if self.floating_floor is not None and self.floating_cap is not None:
            if self.floating_floor > self.floating_cap:
                raise ValueError("floating_floor cannot exceed floating_cap")
        if self.amortization_schedule:
            total_amort = sum(frac for _, frac in self.amortization_schedule)
            if any(frac < 0.0 for _, frac in self.amortization_schedule):
                raise ValueError("Amortization fractions must be non-negative")
            if total_amort > 1.0 + 1e-9:
                raise ValueError("Total explicit amortization fraction cannot exceed 1.0")
        return self


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single scheduled coupon and/or principal cash flow."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    coupon_rate: float
    notional_before: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    dcf: float


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Complete deterministic valuation and risk profile for a single bond."""

    bond_id: str
    settlement_date: date
    clean_price: float
    dirty_price: float
    accrued_interest: float
    clean_pct_par: float
    dirty_pct_par: float
    ytm: Optional[float]
    z_spread: Optional[float]
    macaulay_duration: float
    modified_duration: float
    effective_duration: Optional[float]
    convexity: float
    effective_convexity: Optional[float]
    dv01: float
    option_value: float = 0.0
    option_free_clean_price: Optional[float] = None
    key_rate_durations: Optional[dict[float, float]] = None


@dataclass(frozen=True, slots=True)
class BatchPricingResult:
    """Contiguous vectorized valuation outputs for a batch of bonds."""

    bond_ids: tuple[str, ...]
    clean_prices: tuple[float, ...]
    dirty_prices: tuple[float, ...]
    accrued_interests: tuple[float, ...]
    macaulay_durations: tuple[float, ...]
    modified_durations: tuple[float, ...]
    convexities: tuple[float, ...]
    dv01s: tuple[float, ...]
    elapsed_ms: float


class InvestorCohort(BaseModel):
    """Investor demand cohort for primary issuance & secondary liquidity modeling."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    max_allocation_capacity: float = Field(gt=0.0, description="Max notional demand at high yields")
    reservation_yield: float = Field(ge=-0.05, le=1.0, description="Midpoint yield where demand = 50% capacity")
    yield_sensitivity: float = Field(gt=0.0, description="Logistic slope scale (smaller = steeper/more elastic)")


@dataclass(frozen=True, slots=True)
class ElasticityAnalysisResult:
    """Market-clearing, elasticity, and optimal-issuance output."""

    issue_size: float
    clearing_price: float
    clearing_yield: float
    demand_at_clearing: float
    oversubscription_ratio: float
    point_price_elasticity: float
    point_yield_elasticity: float
    revenue_maximizing_price: float
    max_unconstrained_revenue: float
    liquidity_haircut_pct: float
