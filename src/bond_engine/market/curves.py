"""Deterministic yield curve bootstrapping, interpolation, and parametric NSS fitting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional, Sequence, overload

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares

from bond_engine.core.types import InterpolationMethod


@dataclass(frozen=True)
class ParInstrument:
    """Market quote used for bootstrapping a zero/discount curve."""

    tenor_years: float
    rate: float
    frequency: int = 2
    is_deposit: bool = False


@dataclass(frozen=True)
class NSSParameters:
    """Nelson-Siegel-Svensson 6-parameter yield curve specification."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def zero_rates(self, t: np.ndarray) -> np.ndarray:
        """Evaluate continuously compounded NSS zero rates at tenors t > 0."""
        t_safe = np.maximum(np.asarray(t, dtype=np.float64), 1e-8)
        x1 = t_safe / self.tau1
        x2 = t_safe / self.tau2
        term1 = (1.0 - np.exp(-x1)) / x1
        term2 = term1 - np.exp(-x1)
        term3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
        return self.beta0 + self.beta1 * term1 + self.beta2 * term2 + self.beta3 * term3


class YieldCurve:
    """Vectorized, immutable deterministic discount and zero-rate term structure."""

    def __init__(
        self,
        reference_date: date,
        tenors: Sequence[float] | np.ndarray,
        zero_rates: Sequence[float] | np.ndarray,
        *,
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
        nss_params: Optional[NSSParameters] = None,
    ) -> None:
        self.reference_date = reference_date
        self.interpolation = interpolation
        self.nss_params = nss_params

        if interpolation is InterpolationMethod.NELSON_SIEGEL_SVENSSON:
            if nss_params is None:
                raise ValueError("nss_params must be provided for NELSON_SIEGEL_SVENSSON interpolation")
            if len(tenors) == 0:
                tenors = np.array([0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0], dtype=np.float64)
            self._tenors = np.asarray(tenors, dtype=np.float64)
            self._zero_rates = nss_params.zero_rates(self._tenors)
        else:
            t_arr = np.asarray(tenors, dtype=np.float64)
            z_arr = np.asarray(zero_rates, dtype=np.float64)
            if t_arr.ndim != 1 or z_arr.ndim != 1 or t_arr.size != z_arr.size:
                raise ValueError("tenors and zero_rates must be 1D arrays of equal length")
            if t_arr.size == 0:
                raise ValueError("YieldCurve requires at least one tenor point")
            if np.any(t_arr <= 0.0) or np.any(np.diff(t_arr) <= 0.0):
                raise ValueError("tenors must be strictly positive and strictly increasing")
            if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(z_arr))):
                raise ValueError("tenors and zero_rates must be finite")
            self._tenors = t_arr
            self._zero_rates = z_arr

        self._dfs = np.exp(-self._zero_rates * self._tenors)
        self._log_dfs = -self._zero_rates * self._tenors
        self._spline: Optional[CubicSpline] = None
        if interpolation is InterpolationMethod.CUBIC_SPLINE_ZERO and self._tenors.size >= 3:
            self._spline = CubicSpline(self._tenors, self._zero_rates, bc_type="natural", extrapolate=False)

    @classmethod
    def from_discount_factors(
        cls,
        reference_date: date,
        tenors: Sequence[float] | np.ndarray,
        discount_factors: Sequence[float] | np.ndarray,
        *,
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    ) -> "YieldCurve":
        """Construct a YieldCurve from (tenor, discount_factor) pillars."""
        t_arr = np.asarray(tenors, dtype=np.float64)
        df_arr = np.asarray(discount_factors, dtype=np.float64)
        if np.any(df_arr <= 0.0):
            raise ValueError("Discount factors must be strictly positive")
        zeros = -np.log(df_arr) / t_arr
        return cls(reference_date, t_arr, zeros, interpolation=interpolation)

    @property
    def tenors(self) -> np.ndarray:
        return self._tenors.copy()

    @property
    def pillars_zero_rates(self) -> np.ndarray:
        return self._zero_rates.copy()

    @overload
    def discount_factors(self, t: float) -> float: ...

    @overload
    def discount_factors(self, t: np.ndarray) -> np.ndarray: ...

    def discount_factors(self, t: float | np.ndarray) -> float | np.ndarray:
        """Compute discount factor(s) exp(-z(t)*t) at tenor(s) t in years."""
        scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))

        if self.interpolation is InterpolationMethod.NELSON_SIEGEL_SVENSSON:
            assert self.nss_params is not None
            z = self.nss_params.zero_rates(np.maximum(t_arr, 1e-8))
            dfs = np.where(t_arr <= 0.0, 1.0, np.exp(-z * t_arr))
        elif self.interpolation is InterpolationMethod.LOG_LINEAR_DF:
            t_grid = np.concatenate(([0.0], self._tenors))
            log_df_grid = np.concatenate(([0.0], self._log_dfs))
            log_dfs = np.interp(t_arr, t_grid, log_df_grid)
            # Flat zero-rate extrapolation past longest pillar
            beyond = t_arr > self._tenors[-1]
            if np.any(beyond):
                log_dfs = np.where(beyond, -self._zero_rates[-1] * t_arr, log_dfs)
            dfs = np.where(t_arr <= 0.0, 1.0, np.exp(log_dfs))
        else:
            zeros = self.zero_rates(t_arr)
            dfs = np.where(t_arr <= 0.0, 1.0, np.exp(-zeros * t_arr))

        return float(dfs[0]) if scalar else dfs

    @overload
    def zero_rates(self, t: float) -> float: ...

    @overload
    def zero_rates(self, t: np.ndarray) -> np.ndarray: ...

    def zero_rates(self, t: float | np.ndarray) -> float | np.ndarray:
        """Compute continuously compounded zero rate(s) at tenor(s) t in years."""
        scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))

        if self.interpolation is InterpolationMethod.NELSON_SIEGEL_SVENSSON:
            assert self.nss_params is not None
            zeros = self.nss_params.zero_rates(t_arr)
        elif self.interpolation is InterpolationMethod.LOG_LINEAR_DF:
            dfs = self.discount_factors(np.maximum(t_arr, 1e-8))
            zeros = np.where(t_arr <= 1e-8, self._zero_rates[0], -np.log(dfs) / np.maximum(t_arr, 1e-8))
        elif self.interpolation is InterpolationMethod.CUBIC_SPLINE_ZERO and self._spline is not None:
            t_clamped = np.clip(t_arr, self._tenors[0], self._tenors[-1])
            zeros = self._spline(t_clamped)
            zeros = np.where(t_arr < self._tenors[0], self._zero_rates[0], zeros)
            zeros = np.where(t_arr > self._tenors[-1], self._zero_rates[-1], zeros)
        else:
            zeros = np.interp(t_arr, self._tenors, self._zero_rates)

        return float(zeros[0]) if scalar else zeros

    def forward_rate(self, t1: float, t2: float, *, simple: bool = True) -> float:
        """Compute forward interest rate over [t1, t2] implied by the curve."""
        if t2 <= t1:
            raise ValueError("Forward period must satisfy t2 > t1")
        df1 = self.discount_factors(max(t1, 0.0))
        df2 = self.discount_factors(t2)
        dt = t2 - t1
        if simple:
            return (df1 / df2 - 1.0) / dt
        return float(np.log(df1 / df2) / dt)

    def shifted(self, parallel_bps: float) -> "YieldCurve":
        """Return a new YieldCurve shifted in parallel by parallel_bps basis points."""
        delta = parallel_bps * 1e-4
        if self.interpolation is InterpolationMethod.NELSON_SIEGEL_SVENSSON and self.nss_params is not None:
            shifted_nss = NSSParameters(
                beta0=self.nss_params.beta0 + delta,
                beta1=self.nss_params.beta1,
                beta2=self.nss_params.beta2,
                beta3=self.nss_params.beta3,
                tau1=self.nss_params.tau1,
                tau2=self.nss_params.tau2,
            )
            return YieldCurve(
                self.reference_date,
                self._tenors,
                self._zero_rates + delta,
                interpolation=self.interpolation,
                nss_params=shifted_nss,
            )
        return YieldCurve(
            self.reference_date,
            self._tenors,
            self._zero_rates + delta,
            interpolation=self.interpolation,
        )

    def key_rate_shifted(
        self,
        target_tenor: float,
        bump_bps: float,
        key_tenors: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
    ) -> "YieldCurve":
        """Apply a triangular tent key-rate shift centered at target_tenor."""
        sorted_keys = sorted(key_tenors)
        if target_tenor not in sorted_keys:
            raise ValueError(f"target_tenor {target_tenor} must be in key_tenors {sorted_keys}")
        idx = sorted_keys.index(target_tenor)
        left = sorted_keys[idx - 1] if idx > 0 else None
        right = sorted_keys[idx + 1] if idx < len(sorted_keys) - 1 else None

        # Ensure dense pillar grid covering key tenors so tent interpolation is accurate
        grid = np.unique(np.concatenate([self._tenors, np.asarray(sorted_keys, dtype=np.float64)]))
        base_zeros = self.zero_rates(grid)
        weights = np.zeros_like(grid)
        for i, t in enumerate(grid):
            if left is None and t <= target_tenor:
                weights[i] = 1.0
            elif right is None and t >= target_tenor:
                weights[i] = 1.0
            elif t == target_tenor:
                weights[i] = 1.0
            elif left is not None and left < t < target_tenor:
                weights[i] = (t - left) / (target_tenor - left)
            elif right is not None and target_tenor < t < right:
                weights[i] = (right - t) / (right - target_tenor)

        interp_mode = (
            InterpolationMethod.LINEAR_ZERO
            if self.interpolation is InterpolationMethod.NELSON_SIEGEL_SVENSSON
            else self.interpolation
        )
        return YieldCurve(
            self.reference_date,
            grid,
            base_zeros + weights * (bump_bps * 1e-4),
            interpolation=interp_mode,
        )


def bootstrap_par_curve(
    reference_date: date,
    instruments: Iterable[ParInstrument],
    *,
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
) -> YieldCurve:
    """Bootstrap a zero/discount curve sequentially from deposits and par coupon swaps/bonds."""
    sorted_insts = sorted(instruments, key=lambda x: x.tenor_years)
    if not sorted_insts:
        raise ValueError("At least one ParInstrument is required to bootstrap a curve")

    known_t: list[float] = []
    known_df: list[float] = []

    def interp_df_with_candidate(t: float, t_cand: float, df_cand: float) -> float:
        if t <= 0.0:
            return 1.0
        t_grid = np.array([0.0, *known_t, t_cand], dtype=np.float64)
        log_df_grid = np.array([0.0, *(np.log(known_df)), np.log(df_cand)], dtype=np.float64)
        return float(np.exp(np.interp(t, t_grid, log_df_grid)))

    for inst in sorted_insts:
        T = inst.tenor_years
        if T <= 0.0:
            raise ValueError("Instrument tenor_years must be positive")
        if known_t and T <= known_t[-1]:
            raise ValueError(f"Duplicate or non-increasing instrument tenor: {T}")

        if inst.is_deposit or inst.frequency <= 0:
            df_T = 1.0 / (1.0 + inst.rate * T)
        else:
            dt = 1.0 / inst.frequency
            n_periods = max(1, int(round(T * inst.frequency)))
            coupon_per_period = inst.rate * dt
            # Coupon times up to T (exact step grid; final period at T)
            coupon_times = [k * dt for k in range(1, n_periods)]

            def par_price_residual(df_cand: float) -> float:
                pv = sum(coupon_per_period * interp_df_with_candidate(tk, T, df_cand) for tk in coupon_times)
                pv += (1.0 + coupon_per_period) * df_cand
                return pv - 1.0

            lo_df, hi_df = 1e-10, 1.5
            df_T = float(brentq(par_price_residual, lo_df, hi_df, xtol=1e-13, rtol=1e-13, maxiter=100))

        known_t.append(T)
        known_df.append(df_T)

    return YieldCurve.from_discount_factors(
        reference_date,
        known_t,
        known_df,
        interpolation=interpolation,
    )


def fit_nelson_siegel_svensson(
    reference_date: date,
    tenors: Sequence[float] | np.ndarray,
    observed_zero_rates: Sequence[float] | np.ndarray,
) -> YieldCurve:
    """Calibrate a 6-parameter Nelson-Siegel-Svensson yield curve via bounded nonlinear least squares."""
    t_arr = np.asarray(tenors, dtype=np.float64)
    y_arr = np.asarray(observed_zero_rates, dtype=np.float64)
    if t_arr.size < 4 or t_arr.size != y_arr.size:
        raise ValueError("NSS calibration requires at least 4 matching (tenor, zero_rate) observations")

    long_rate = float(y_arr[-1])
    short_slope = float(y_arr[0] - long_rate)
    x0 = np.array([long_rate, short_slope, 0.0, 0.0, 1.5, 5.0], dtype=np.float64)
    lower = np.array([-0.10, -0.50, -0.50, -0.50, 0.05, 0.10], dtype=np.float64)
    upper = np.array([0.50, 0.50, 0.50, 0.50, 30.0, 50.0], dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        nss = NSSParameters(*params.tolist())
        return nss.zero_rates(t_arr) - y_arr

    sol = least_squares(residuals, x0=np.clip(x0, lower + 1e-4, upper - 1e-4), bounds=(lower, upper), ftol=1e-12, xtol=1e-12)
    fitted = NSSParameters(*sol.x.tolist())
    return YieldCurve(
        reference_date,
        t_arr,
        y_arr,
        interpolation=InterpolationMethod.NELSON_SIEGEL_SVENSSON,
        nss_params=fitted,
    )
