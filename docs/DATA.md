# Data: sources, terms of use and how to obtain them

**No market data are distributed with this repository.** `data/raw/`, `data/processed/` and
`data/results/` are excluded by `.gitignore` and have never been committed (checked over the
full git history, 2026-11-12). Every download is stored locally as an immutable snapshot with
a SHA-256 manifest, so a given run's inputs can be identified exactly.

| Data | Source | Used for | Redistribution |
|---|---|---|---|
| SPY, EFA, IEF, LQD, XIU.TO daily prices and dividends; ^VIX; ^SP500TR (cross-check only) | Yahoo Finance, via the open-source `yfinance` library | Portfolio returns, range-based variance, VIX features | **Not redistributed.** Yahoo's terms restrict redistribution, and `yfinance` is an unofficial interface intended for personal and research use. Users download their own copy. |
| 10-year and 3-month Treasury par yields | US Department of the Treasury, [daily par yield curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve) | Term-spread feature (10-year minus 3-month) | US government data; not redistributed here. |
| BAA10Y (Moody's Baa yield minus 10-year Treasury), T10Y3M (10-year minus 3-month Treasury): **v1.0.0 only** | FRED, Federal Reserve Bank of St. Louis | Nothing since 2026-12-24 | **No longer downloaded or used.** See below. |
| Synthetic prices | Generated in code (`provider: synthetic`) | Tests and the offline demo | Freely reproducible from the code |
| Simulation study outputs | Generated in code (`alphalab.backtest.calibration`) | Report §6.1 | Reproducible from the code and seed; not committed |

## Why FRED was removed (2026-12-24)

Read on 2026-12-23, [FRED's terms](https://fred.stlouisfed.org/legal/) do not allow its data to be used to
develop or train machine learning, personal and educational use included. Four models here are trained on
features, so the two FRED series had to go. (This is the project's reading of the terms, not legal advice.)

- **Term spread:** the same quantity now comes from the Treasury itself. Over 1993–2026 the two sources agree
  on 8,459 of 8,460 common days (they differ by 0.10 on 1999-10-01).
- **Gaps:** the Treasury's file has no 3-month yield on 2008-12-10, 2008-12-18 and 2008-12-24. Those days stay
  empty, so the previous day's spread is carried for one session. Nothing is filled in.
- **Credit spread:** dropped without a replacement. It is built on Moody's Baa yield, whose notice asks for
  Moody's written consent.

The change and what it means for the pre-registered design: `docs/RESEARCH_DESIGN.md`, Deviation 11.

## How to obtain the data legitimately

1. Install the project (README, "Installation and usage").
2. Run `alphalab ingest --config configs/<config>.yaml` for each portfolio
   (`risk_p1_spy.yaml`, `risk_p2_balanced.yaml`, `risk_p3_xiu.yaml`). This downloads prices
   and VIX from Yahoo Finance and two yields from the US Treasury for your own use, and saves
   hashed snapshots under `data/raw/`.
3. Run `alphalab build`, then `forecast` and `backtest` with the same config.

**Reproducibility caveat.** Yahoo Finance revises history (dividends, splits, occasional
price corrections), so a new download may differ slightly from the snapshots behind the
logged results (P1 prices `20261106T222941Z_e325d363`; P1 features `20261106T222947Z_d0d2e72e`
for v1.0.0, `20261224T050933Z_49b4d0ca` since 2026-12-24). With the v1.0.0 snapshots and
`requirements-lock.txt`, the P1 forecasts and backtests rebuilt bit-for-bit (verified in fresh
clones on 2026-11-07 and 2026-11-12; `docs/RESULTS_LOG.md`). Since a macOS update on 2026-12-02 the
GARCH-type and HAR forecasts no longer match to the last bit (`docs/LIMITATIONS.md` #14). For the four
models that use features, the rebuild is not repeated: it would train them on FRED data. The snapshots
are not published; sharing them privately for verification (for example with a supervisor) is
possible only where the data providers' terms allow it.

## Licensed data (not used)

The provider interface has a documented CRSP stub. CRSP and similar licensed data must never
be committed; a partner project would keep such data on its own systems.
