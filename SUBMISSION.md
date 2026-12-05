**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Swastik Mishra  
**Institution & Roll Identifier:** VIT Bhopal | 23BCE11357  
**GitHub Repository Link:** https://github.com/NCG77/yubi-bond-engine  
**Target Commit Hash:** c6cfa01df97b1f2ce4be8d9519bc42f420ea4245

---

## 1. Problem Definition
Fixed-income pricing desks need deterministic valuation across varied bond structures—bullet, zero-coupon, step-up, floating, amortizing, and callable/puttable issues—under consistent yield curves, day-count and holiday-rolling conventions, and primary-issuance demand models, while still keeping batch throughput high and staying within strict numerical tolerances.

## 2. Solution Approach with Use Case
1. **Market Calibration:** Given deposit and par-swap quotes, the market module bootstraps a discount curve and fits a 6-parameter Nelson-Siegel-Svensson (NSS) parametric curve.
2. **Schedule Compilation:** Validated `TermSheet` definitions compile into deterministic cash-flow schedules with calendar-aware date rolling, stub handling, and amortization tracking.
3. **Dual-Precision Valuation & Risk:** Flattened NumPy Structure-of-Arrays (SoA) buffers price large batches in vectorized passes and are checked against a 50-digit `Decimal` reference oracle; callable and puttable bonds are priced on a calibrated Black-Derman-Toy (BDT) binomial lattice.
4. **Primary Clearing & Elasticity:** Bookbuilding models investor demand cohorts to find the market-clearing price/yield, the unconstrained revenue-maximizing price, and secondary liquidation haircuts.
- **Design Choice:** Compiling schedules once into `PreparedBond` arrays separates Python `date` manipulation from numerical discounting, keeping batch valuation fast without introducing Cython or C++ build dependencies.

## 3. User Interface Design
Includes a Click CLI (`run`, `bench`, `serve`) that prints summary metrics and writes `artifacts/evaluation_report.json`, alongside a FastAPI service (`POST /price`, `POST /price/batch`, `POST /elasticity/clear`) with a single-page HTML Inspector at `GET /`.

## 4. System Architecture & Technical Approach
- **Math Formulation:** Discounting supports Street periodic $(1+y/m)^{-m t_i}$, Exact-DCF, Annual-XIRR, and Continuous $e^{-y t_i}$. Day-count fractions reduce to exact rational `(num, den)` pairs shared between `float64` and `Decimal(50)`. Embedded options calibrate $r_{i,j}=u_i e^{2j\sigma\sqrt{\Delta t}}$ using forward Arrow-Debreu state prices and backward induction $V_{i,j}=\min(\max(V^{\text{hold}}_{i,j},K_{\text{put}}),K_{\text{call}})+CF_i$. Demand elasticity pairs cohort logistic curves $Q_s(y)=C_s\sigma((y-y_s)/\tau_s)$ with duration chain-rule sensitivity $\varepsilon_d(P)=\frac{P}{Q}\frac{dQ}{dy}\frac{-1}{D_{\text{mod}}P_{\text{dirty}}}$.
- **Data Structures & Solvers:** Frozen Pydantic v2 models and `slots=True` `CashFlow` records; contiguous `float64` arrays aggregated via `np.add.reduceat`; safeguarded Newton-Raphson with `brentq` fallback for YTM, and `brentq` root-finding for Z-spread and market-clearing yields.

## 5. Invariants, Concurrency & Edge Conditions
- **Checked Invariants:** (1) `|Dirty - (Clean + Accrued)| < 1e-12`; (2) Par-bond identity (`Clean == Par`, `Accrued == 0` on coupon dates); (3) Day-count additivity and antisymmetry; (4) Strict price-yield monotonicity and convexity; (5) BDT option bounds $P_{\text{call}} \le P_{\text{straight}} \le P_{\text{put}}$; (6) Revenue optimum $|\varepsilon_d(P_{\text{rev}})| = 1$; (7) Bit-identical multi-threaded and SIMD outputs.
- **Edge Cases Covered:** Leap-day Feb-29 schedules, `30E/360 ISDA` February maturity handling, long/short front and back stubs, weekend payment-delay settlement (`accrual_end <= settlement < payment_date`), when-issued and expired bonds, negative yields (`-2%`), and 1-day maturities.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, Windows 10 (8 logical CPUs, 7.8 GB RAM); 10-pillar bootstrapped curve (6.45%–7.45%, NSS RMSE = `2.1292 bps`), 10,000 seeded heterogeneous bonds (`373,709` cash flows).
- **Accuracy & Invariants:** Max relative error vs. `Decimal(50)` across 200 heterogeneous bonds = `1.053e-14`; `Clean+Accrued=Dirty` max error = `1.421e-14`; YTM round-trip max error = `2.945e-13`; option bounds (`99.1264 <= 101.3285 <= 103.3006`); primary clearing (`Size=750`, `ClearPx=99.5182`, `ClearYTM=8.3697%`, $\varepsilon_d=-30.7872$, $\varepsilon_d(P_{\text{rev}})=-1.000000$).
- **Performance:** 10k Yield SIMD batch = `77.935 ms` (`128,311.7 bonds/s`); 10k Curve SIMD batch = `42.655 ms` (`234,439.1 bonds/s`); schedule prep = `791.1 bonds/s`; scalar full price latency `p50=314.4 us`, `p95=2,304.1 us`, `p99=31,061.4 us`; RSS delta = `35.75 MB`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Keeping schedule construction in pure Python favors maintainability and exact `Decimal` parity over cold prep speed (`~1.26 ms/bond`), which amortizes quickly when reusing `PreparedBond` buffers across yield or curve shifts.
- **10× Scale Bottlenecks & Next Steps:** At 100k+ bonds (~3.7M cash flows), pure-Python `date` schedule generation (`12.6s` at 10k -> `~126s` at 100k) dominates runtime. Splitting `prepare_bond` across `ProcessPoolExecutor` workers with integer epoch-day arithmetic and storing `PreparedBond` slabs in memory-mapped NumPy/Arrow buffers would remove that bottleneck.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Human-led architecture, mathematical formulation, implementation, and test design, with standard IDE autocomplete and linting assistance for boilerplate formatting.
- **Debugging & Fixes Applied:**
  1. *Sparse Par-Curve Bootstrap:* Early interpolation with clamped `np.interp` for intermediate coupon dates between sparse pillars (15Y–30Y) held `DF(t)` flat past 15Y and drove `DF(30Y)` negative; switched to `brentq` root-finding over log-linear interpolated `DF(T_k)`.
  2. *Weekend Payment-Delay Indexing:* `compute_cashflow_times` initially indexed `future[0]` as the active accrual period, raising a `(5,) vs (4,)` shape mismatch when settlement fell on a Sunday after a coupon accrual end whose payment rolled to Monday. Fixed by explicitly pricing unpaid `future[:active_idx]` flows before cumulative stepping.
