# Known limitations

Research-design limitations of the risk study (statistical power, univariate portfolio
approach, tuning budget, ...) are listed in [RESEARCH_DESIGN.md §9](RESEARCH_DESIGN.md).
This file lists limitations of the **code and data as built**, ordered roughly by how much
they can distort conclusions.

1. **Survivorship bias.** Severe for the archived stock-selection universe
   (`configs/yahoo_us_core.yaml`, a hand-picked list of today's large caps). Much smaller
   for the risk study, which uses indices and ETFs that did not delist. It remains in the
   sense that we study markets that *survived and grew* (US, Canada). A full fix for
   stock-level work is CRSP with point-in-time membership and delisting returns (`DLRET`).
2. **The price source may not be downloaded again (found 2026-12-24).** Yahoo's terms do not allow
   automated collection without its permission. `yfinance`, an unofficial library that reads an
   undocumented Yahoo address, is not that permission (`docs/DATA.md`). New downloads are switched
   off. The results rest on copies collected on 2026-11-06, which cannot be extended, refreshed or
   passed on, so nobody else can rebuild them from this repository. Treat Yahoo's numbers as a
   teaching and prototyping source, never as ground truth.
3. **Vendor restatements.** Yahoo re-adjusts history after every new split, and data can
   be silently corrected. Immutable snapshots make *your* runs reproducible, but two
   snapshots taken months apart may legitimately differ.
4. **Ticker ≠ identity.** For Yahoo, `security_id` is the ticker. Ticker changes, reuse
   and mergers are not handled. CRSP `PERMNO` solves this.
5. **Close-to-close, no costs.** Returns assume you trade at the close with no spread,
   commission, slippage or market impact. Fine for factor research; insufficient for
   strategy P&L.
6. **Currency.** No FX handling. Mixing USD and CAD listings (e.g. `RY.TO`) would mix
   currencies. Keep a single-currency universe until FX conversion is added.
7. **One calendar per run.** Gap checks, month completeness and synthetic dates use a
   single exchange calendar (`calendar:` in the config, default NYSE `XNYS`). A universe
   mixing exchanges with different holidays (e.g. NYSE + Toronto) will see false gaps or
   `non_session_date` warnings for the other exchange. The calendar also includes
   unscheduled closures (Hurricane Sandy 2012-10-29, 2025-01-09) that were only known
   in hindsight; this affects bookkeeping only, never signal values. It covers
   1925-01-01 to about one year ahead; dates outside that range are not supported.
   *(M1's Mon–Fri calendar, which wrongly dropped months ending on Good Friday, was
   replaced in M2.)*
8. **Dividends only as cash on ex-date.** Special dividends, return of capital, spin-offs
   and rights issues are not modelled separately. Spin-offs in particular can appear as
   large negative price-only days.
9. **No intraday or point-in-time fundamentals** yet; earnings/book data come later.
10. **The Yahoo download path is no longer tested live.** Its live test passed on the owner's Mac
    in November 2026 and was removed when downloads were switched off (#2). Offline tests cover the
    refusal, the format conversion and the download loop, with a stand-in for `yfinance`. The one
    live test left (`pytest -m network`) asks the US Treasury for two yields.
11. **SPY vs S&P 500 TR index, before 2009 (open).** Our SPY total return tracks `^SP500TR`
    to within 0.13%/yr over 1993–2026 (about the expense ratio), and daily correlation is
    about 0.999 from 2009 on. But in 1993–2008 daily correlation is only 0.94–0.98, with up
    to 59 days a year differing by more than 0.5%. Cause not yet established (closing-time
    differences or stale index prints are candidates), and daily risk forecasts are sensitive to
    this. The check once planned here (the P1 models on `^SP500TR`) is dropped, and no result of it
    was ever reported: the series came from Yahoo (#2), and S&P's own terms allow personal use only.
12. **XIU.TO year-end reinvested distributions (resolved 2026-11-06, Clarification 6: 3 dates
    corrected at build).** Some December
    "dividends" (e.g. $0.46 on 2000-12-27, 3.5% of price) come with no price drop. That is
    typical of reinvested (non-cash) distributions with unit consolidation. Treating them
    as cash creates fake gains (+3.8% that day). Must be resolved, for example by
    cross-checking against Yahoo's adjusted close or iShares distribution records, before
    P3 results are used. Related: Yahoo shows XIU trading on 2001-09-11 (a partial TSX
    session before the halt), which `exchange_calendars` marks closed; the row is kept and
    flagged as `non_session_date`.
13. **Feature timing and proxies.** Treasury yields are read as published today (the *latest
    vintage*). That is harmless for market yields, which are practically never revised, but
    would not be point-in-time for macro series. The Treasury gives no 3-month yield for
    2008-12-10, -18 and -24; the previous day's spread is carried instead of a guess.
    VIX settles at 4:15 pm ET, after the equity close: fine
    for an end-of-day forecast, not for one produced at 4:00 pm. Range-based variance
    ignores the overnight gap, so it understates total variance. P3 (Canada) uses US
    stress indicators (VIX, US spreads) as global proxies.
14. **Quantile forest implementation detail and library dependence (found 2026-11-07 by the
    clean-clone check).** All QRF results used `quantile-forest` 1.4.2 with its defaults:
    `max_samples_leaf=1` (each leaf keeps ONE training value, so a forecast distribution
    has ~300 values, one per tree) and linear quantile interpolation. That is coarser than
    Meinshausen's original QRF, which keeps every leaf value, and may contribute to the QRF's
    poor deep-tail results; the model was not changed after the fact (results are frozen).
    Version 1.5.0 gives materially different quantiles even with these settings pinned
    (about 20–40% at the 5% level in a test case), so QRF results reproduce only with the
    locked versions in `requirements-lock.txt`, which the setup script installs.
    Even with locked versions, QRF output is not bit-identical across machines: a small test
    forest gave a different FZ0 on a GitHub Linux runner than on the Mac (2026-11-08), while
    HS on the same data matched exactly. Tree splits are sensitive to last-bit floating-point
    differences (likely CPU-specific numerical kernels; not verified). The bit-identical
    reproduction claim therefore holds on the original Mac setup, not across platforms.
    **A macOS update also ends it (found 2026-12-24).** NumPy and SciPy do their linear
    algebra in Apple's Accelerate library, which belongs to macOS and not to the locked
    packages. This Mac went from macOS 26.3.1 to 27.2.1 on 2026-12-02. With the same code,
    packages and returns, HS and EWMA still match v1.0.0 to the last bit; GARCH-t,
    GJR-GARCH-t, FHS-GJR and HAR-FHS do not. HAR differs in the 15th digit, the GARCH family
    usually in the 6th or 7th. The exception is GARCH-t on the rolling window, up to 20% on
    single days: 31 of its 312 refits fail in one run but not in the other, and after a failed
    refit the previous parameters are kept. Scores hardly move: mean FZ0 by at most 0.0016
    (FHS-GJR: 0.00002), and none of the 84 conditional-coverage verdicts changes. The cause is
    inferred by elimination, not proven: the old macOS is not available here. Repeated runs on
    the new version are identical.

15. **Late supplementary tests (DQ and Acerbi–Szekely Z2).** Both were pre-registered but
    implemented after the lockbox was opened (2026-11-07 and 2026-11-08), so they are
    reported for the development samples only. Z2's p-value assumes a Student-t tail shape
    matched to each model's median ES/VaR ratio, a zero location, and a shape that does not
    change over time; it is an approximation to simulating from each model's own predictive
    distribution, which is not stored.

16. **Ten-day results are descriptive and use one scaling rule (Clarification 8).** The
    10-day table scales 1-day forecasts by √10 rather than modelling 10-day losses directly
    (no multi-step GARCH simulation, no ML trained on 10-day targets), so it measures
    whether √10 scaling holds for each model, not the best achievable 10-day forecast.
    Only 4–7 breaches are expected at 1% (414–653 non-overlapping windows), so no tests are
    run. Development samples only.

17. **ESR backtest: added late; asymptotic p-values; one fragile series (Addition 9).** The
    ESR test was not pre-registered; it was added on 2026-11-10, after the lockbox was
    opened, so it is exploratory and run on development samples only.
    - *Serial dependence invalidates the asymptotic p-values.* The ESR covariance (esreg's,
      like the paper's) assumes serially uncorrelated scores. On our series they are
      autocorrelated in most cells (Ljung–Box rejects at 1% in 81–98% of 132 cells;
      long-run / iid variance of the ES score median 1.9, up to 4.2; smallest for FHS-GJR
      and GJR-t, 1.1). The asymptotic p-values are therefore too small, by an amount that
      differs by model, and are treated as descriptive. The autocorrelation itself is a
      sign of misspecification, so models with it are unlikely to be well calibrated anyway.
    - *Size in simulation:* with correct forecasts (scores then have no autocorrelation)
      the strict test rejected 2.5–7.3% at 5% and the one-sided intercept test 0–3%
      (conservative: not rejecting is weak evidence). Two data-generating processes only.
    - *Block bootstrap, first-order only.* The calibrated p-values use a circular block
      bootstrap (block ⌈T^{1/3}⌉ = 17–19 days). Its validity rests on asymptotic theory under
      weak dependence and stationarity; expanding-window forecasts are not strictly
      stationary, the block length is a rule of thumb, and its finite-sample size was not
      simulated (too costly). Results with another block length may differ.
    - *Inherited esreg defect (degenerate start).* esreg's starting value for its
      location-scale fit can set a fitted sd to ~0, after which the covariance is invalid.
      It affects P1 lasso QR at every level (no ESR values) and some bootstrap resamples
      (counted as failures); it is the likely cause of the lasso-QR disagreement with esreg
      noted below. The bootstrap p-values also rest on a conditional first-order argument
      (stationarity, mixing, moments) checked by simulation, not proved for this estimator.
    - *Covariance depends on a location-scale model.* esreg's variance estimator (ported here)
      models Y's conditional mean and scale as linear in the forecast. For lasso QR that
      linear scale fits worse than a log-linear one and esreg's start for it is degenerate
      on P1 (its ES forecasts are continuous and varied: an earlier note here calling them
      "heavily floored and tied" was wrong). Lasso QR's ESR results are quarantined
      (Addition 9, amendment 8); before that, they differed from esreg by up to about 40%
      in the intercept t, against < 5% for every other model.
    - *Reference differences:* the port matches esreg to a median 0.5% (Wald) when esreg's
      own location-scale optimisation is run to convergence. Unmodified esreg stops that
      optimisation early, which alone changes its Wald by up to ~60% on some series; our
      numbers therefore differ from a plain `esback::esr_backtest` call on those series.
18. **Inference status of the backtests after the ESR failure (2026-11-11).** ESR inference
    is retired (Addition 9, amendment 11): its bootstrap over-rejected under serially
    dependent tail hits (block 20: up to 25% at nominal 5%). That failure is specific to
    ESR, but it is a warning for every test used on persistent daily risk data, so each was
    re-examined (`docs/EVIDENCE_STATUS.md`). Coverage (Christoffersen IND/CC) and DQ test
    nulls under which dependence is the alternative, so they remain supported, with
    few-hits caveats at 1% (DQ is known to be over-sized at low α). Diebold–Mariano, the
    Model Confidence Set and the H3 HAC regression are asymptotically dependence-robust but
    their finite-sample size under persistent, heavy-tailed FZ0 differentials is unchecked;
    their p-values and MCS memberships are provisional. McNeil–Frey (few hits) and Z2
    (assumed tail shape) are also unchecked. Means, ranks, hit rates and other estimates are
    unaffected.
19. **Most comparison tests are mis-sized on these data (Milestone 16, 2026-11-12).** A
    frozen simulation study found Diebold–Mariano, the Model Confidence Set and the H3 HAC
    regression over-reject badly when the loss differential has a slowly mean-reverting
    component of the strength suggested by the real FZ0 series (DM up to 50% at nominal 5%,
    MCS up to 99% false exclusions at 10%); fixed-b DM and block-40 MCS do not fix it. Their
    p-values and MCS memberships are therefore descriptive only. The exact distortion depends
    on persistence beyond lag 100, which the sample cannot pin down, but even the
    median-matched design fails. Also unsupported: DQ at 1%, McNeil–Frey in most cells, Z2,
    Kupiec at 1% and IND at 5% for lockbox-length samples. Christoffersen CC remains
    supported everywhere. "Supported" means within the simulated dependence envelope only.
20. **Features changed after every result was known (2026-12-24, Deviation 11).** FRED's terms
    do not allow training machine learning on its data, so the credit spread was dropped and
    the term spread now comes from the US Treasury. The re-run uses the development sample
    whose results had already been seen: it shows how much the four feature-based models
    leaned on the credit spread, and is not new out-of-sample evidence. The lockbox was not
    re-run, so every lockbox number is v1.0.0's, with FRED features. The credit-spread part
    of H4 can no longer be tested. The stored FRED values were deleted on 2026-12-25
    (`docs/DATA.md`), so nobody can rebuild v1.0.0's four feature-based models any more, their
    lockbox results included. Their saved forecasts and results are kept.
21. **Every tree-model result rests on one draw of luck (found 2026-12-24).** Forests are fitted
    with one random seed, and boosting reacts to changes in the 16th digit of its inputs. On the
    re-run's data, seed 1 instead of 0 moves the quantile forest's mean FZ0 by up to 0.39 (60/40,
    99%) and the RF-volatility hybrid's by up to 0.009. Single dates move more: the hybrid's
    highest 99% VaR in March 2020 is 7.5% with one seed and 11.0% with the other (v1.0.0: 11.3%).
    The main development findings are the same with either draw: 10–12 of 12 coverage failures
    per ML model, 36 of 36 crisis cells worse, the hybrid ahead in calm periods in 11 of 12. Who
    leads on SPY at 95%, the hybrid or FHS-GJR, is not: the sign changes with the seed. Only one
    extra draw per setting was made, and none for v1.0.0's own features or the lockbox.
