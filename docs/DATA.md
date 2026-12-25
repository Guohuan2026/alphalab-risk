# Data: sources, terms of use and what can be rebuilt

**No market data are distributed with this repository.** `data/raw/`, `data/processed/` and
`data/results/` are excluded by `.gitignore` and have never been committed (checked over the
full git history, 2026-11-12). Every download is stored locally as an immutable snapshot with
a SHA-256 manifest, so a given run's inputs can be identified exactly.

| Data | Source | Used for | Redistribution |
|---|---|---|---|
| SPY, EFA, IEF, LQD, XIU.TO daily prices and dividends; ^VIX; ^SP500TR (cross-check only) | Yahoo Finance, collected on 2026-11-06 with the open-source `yfinance` library | Portfolio returns, range-based variance, VIX features | **Not redistributed, and no longer downloaded** since 2026-12-24. See below. |
| 10-year and 3-month Treasury par yields | US Department of the Treasury, [daily par yield curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve) | Term-spread feature (10-year minus 3-month) | US government data; not redistributed here. |
| BAA10Y (Moody's Baa yield minus 10-year Treasury), T10Y3M (10-year minus 3-month Treasury): **v1.0.0 only** | FRED, Federal Reserve Bank of St. Louis | Nothing since 2026-12-24 | **No longer downloaded, used or stored.** See below. |
| Synthetic prices | Generated in code (`provider: synthetic`) | Tests and the offline demo | Freely reproducible from the code |
| Simulation study outputs | Generated in code (`alphalab.backtest.calibration`) | Report §6.1 | Reproducible from the code, the seed and the saved P1 results (it reads their list of trading days); not committed |

## Why Yahoo downloads stopped (2026-12-24)

[Yahoo's Terms of Service](https://legal.yahoo.com/ca/en/yahoo/terms/otos/index.html) (section 2(d)(ix)) do
not allow collecting its data with automated tools without Yahoo's permission, whatever the purpose. They
make no exception for personal, educational or research use. `yfinance` is an automated tool that Yahoo has
not approved, so using it is not permission. (This is the project's reading of the terms, not legal advice.)

**Correction.** Until 2026-12-24 this page only said that Yahoo restricts redistribution, and that `yfinance`
is meant for personal and research use. That is how the library describes itself, not a permission from Yahoo.
The prices and VIX values behind the published results were collected this way on 2026-11-06, without
permission. The rule was already in the
[terms in force that day](https://web.archive.org/web/20261101150422/https://legal.yahoo.com/ca/en/yahoo/terms/otos/index.html).

What changed:

- **`alphalab ingest` refuses to contact Yahoo.** The setup script, the Makefile and the live test no longer
  try to. Someone who does have Yahoo's permission can set `have_permission: true` under `provider_options` in
  a config.
- **No result changed.** The stored copies from 2026-11-06 are still the inputs of the published results. They
  are not published, and not passed on for checking either (for example to a supervisor): Yahoo asks for
  written permission for that too.
- **A replacement source is not decided.** It would be a change to the pre-registered design, recorded in
  `docs/RESEARCH_DESIGN.md` before any re-run.

VIX belongs to Cboe and the S&P 500 index to S&P Dow Jones Indices. The terms on their own websites ask for
written permission before values are stored in a database or passed on
([Cboe](https://www.cboe.com/global-disclaimers), [S&P](https://www.spglobal.com/en/terms-of-use)).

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
- **Stored copies:** deleted on 2026-12-25, because FRED's terms ask for every copy to be destroyed once a term
  has been broken. These were the data files of the three raw feature snapshots and the three feature tables
  built from them. The snapshots' manifests are kept: they hold no FRED values, only the SHA-256 hashes that
  show what v1.0.0 used.

The change and what it means for the pre-registered design: `docs/RESEARCH_DESIGN.md`, Deviation 11.

## What you can run

1. **Without market data** (anyone): install the project (README, "Installation and usage"), then `make ci` for
   lint and the offline tests, and `make synthetic` for the data pipeline on generated prices.
2. **With your own licensed prices:** add a source under `src/alphalab/data/providers/`. `base.py` describes the
   interface; `crsp.py` is a documented stub.
3. **The published results cannot be rebuilt from this repository alone**, because their inputs are not in it.
   That includes the simulation study of report §6.1: it draws its own numbers, but it reads the list of P1
   trading days from the saved P1 results.

**Reproducibility on the author's computer.** The inputs of the logged results are identified by their
snapshots (P1 prices `20261106T222941Z_e325d363`; P1 features `20261106T222947Z_d0d2e72e` for v1.0.0,
`20261224T050933Z_49b4d0ca` since 2026-12-24). With the v1.0.0 snapshots and `requirements-lock.txt`, the P1
forecasts and backtests rebuilt bit-for-bit (verified in fresh clones on 2026-11-07 and 2026-11-12;
`docs/RESULTS_LOG.md`). Since a macOS update on 2026-12-02 the GARCH-type and HAR forecasts no longer match to
the last bit (`docs/LIMITATIONS.md` #14). **The four models that use features can no longer be rebuilt as they
were in v1.0.0**, their 2023-2026 results included, because their FRED inputs were deleted on 2026-12-25. Their
saved forecasts and results are kept. A fresh copy could not replace the price snapshots either, because Yahoo
revises history (dividends, splits, occasional price corrections).

## Licensed data (not used)

The provider interface has a documented CRSP stub. CRSP and similar licensed data must never
be committed; a partner project would keep such data on its own systems.
