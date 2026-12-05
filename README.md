# Yubi High-Precision Bond Pricing Engine

Fixed-income pricing, schedule generation, BDT option-lattice valuation, yield-curve bootstrapping, and primary-issuance price-elasticity engine (Problem Statement 1).

## Running the Project

Run the full evaluation pipeline (curve bootstrapping, 50-digit `Decimal` parity check, option lattice bounds, primary-issuance elasticity clearing, concurrency check, and 10,000-bond SIMD benchmark):

```bash
python run.py run
```

Using Docker or Make:

```bash
# Docker (Python 3.11.5)
docker build -t yubi-bond-engine:1.0.0 . && docker run --rm yubi-bond-engine:1.0.0

# Make
make run
```

Run the test suite:

```bash
python -m pytest
```

Start the FastAPI service and Desk Inspector UI (`http://127.0.0.1:8000/`):

```bash
python run.py serve
```

## Project Layout

```text
yubi-bond-engine/
├── README.md                 # Setup, usage, and architecture notes
├── SUBMISSION.md             # Technical write-up and benchmark summary
├── Dockerfile                # Pinned Python 3.11.5 container build
├── pyproject.toml            # Package metadata, pinned deps, pytest config
├── requirements.txt          # Pinned runtime and dev dependencies
├── Makefile                  # run, test, bench, serve, and docker targets
├── run.py                    # Local CLI entrypoint (adds src/ to sys.path)
├── src/
│   └── bond_engine/
│       ├── core/             # TermSheet, CashFlow, and PricingResult models
│       ├── calendars/        # Holiday calendars & business-day rolling (EOM-aware)
│       ├── conventions/      # 7 ISDA/ICMA day-count conventions (float64 & Decimal-50)
│       ├── schedules/        # Fixed, zero, step-up, floating, amortizing, stub schedules
│       ├── market/           # Par-curve bootstrapping, log-linear/spline/NSS curves
│       ├── pricing/          # SIMD SoA batch engine, Decimal-50 oracle, BDT option lattice
│       ├── elasticity/       # Multi-cohort demand curves, clearing price, revenue-max, haircuts
│       ├── benchmarks/       # Synthetic portfolio generator & throughput benchmarks
│       ├── api/              # FastAPI REST endpoints & single-page HTML Inspector UI
│       └── cli.py            # Click CLI (`run`, `bench`, `serve`)
└── tests/
    ├── test_conventions_and_schedules.py
    ├── test_invariants.py
    ├── test_curves_and_elasticity.py
    └── test_api_and_adversarial.py
```

## Execution Flow

```text
Market Quotes (Deposits + Par Swaps)
   │
   ▼
[market/curves.py] ──► Sequential Brent Bootstrap + Nelson-Siegel-Svensson Fit
   │
   ▼
TermSheet (Pydantic v2 Validated) ──► [calendars/ + conventions/ + schedules/]
   │                                       │
   │                                       ▼
   │                         CashFlow Schedule (Fixed/Step/Float/Amort/Stubs)
   │                                       │
   ├───────────────────────────────────────┼─────────────────────────────────┐
   ▼                                       ▼                                 ▼
[pricing/engine.py]               [pricing/oracle.py]               [pricing/lattice.py]
Contiguous SoA NumPy              50-Digit Decimal                  Calibrated BDT Tree
`np.add.reduceat` Batch           Reference Oracle                  Callable / Puttable Risk
   │                                       │                                 │
   └───────────────► Parity & Invariant Audit (<1e-11) ◄─────────────────────┘
                                           │
                                           ▼
                                [elasticity/demand.py]
                Multi-Cohort Clearing Price, Point Elasticity, Liquidity Haircut
```

## Implemented Features

- **Day-Count & Business-Day Conventions**: `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` (including long/short stubs), `30/360_US`, `30E/360`, `30E/360_ISDA`; `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING` with `WEEKEND_ONLY`, `INDIA_NSE_CCIL`, `US_SIFMA`, and `TARGET2` calendars.
- **Term Sheets**: Bullet fixed, zero-coupon, step-up coupons, forward-projected floaters with floors/caps, equal/custom amortizing sinking funds, explicit `first_coupon_date`/`penultimate_coupon_date`, and front/back stubs.
- **Valuation & Risk**: Clean/dirty price, accrued interest, safeguarded Newton-Raphson + Brent YTM solver, Brent Z-spread solver, Macaulay/Modified/Effective duration, analytical/effective convexity, DV01, Key-Rate Durations (KRDs), and Black-Derman-Toy (BDT) binomial lattice pricing for callable/puttable bonds.
- **Price Elasticity of Demand**: Isoelastic, discrete limit-orderbook (with pro-rata allocation), and smooth multi-cohort logistic reservation-yield curves solving primary market-clearing price/yield, Marshallian revenue-maximizing price ($|\varepsilon_d|=1$), and secondary block liquidation haircuts.
