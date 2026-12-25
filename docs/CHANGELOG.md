# Changelog

Dates are those of the commits. Research results are logged in full, in the order they were
seen, in `RESULTS_LOG.md`; this file summarises versions.

## Unreleased (2026-12-24): FRED data removed, Yahoo downloads stopped

- **Stored FRED values deleted (2026-12-25).** v1.0.0's four feature-based models can no longer be
  rebuilt; their saved forecasts and results are kept (`DATA.md`, LIMITATIONS #20). No code changed.
- **Yahoo downloads switched off.** Yahoo's terms do not allow automated collection without its
  permission (`DATA.md`). `alphalab ingest` now stops with a message, and exit code 2, for any
  config that asks for Yahoo data; `have_permission: true` under `provider_options` is for someone
  who has that permission. The setup script and guide end with the offline demo, `make yahoo` is
  gone, and the only live test left asks the US Treasury. Stored snapshots still build, and no
  result changed.
- **Term spread from the US Treasury** (`providers/treasury.py`) instead of FRED, and **no credit
  spread any more** (it was built on Moody's data): 17 features become 15. Reason: FRED's terms
  do not allow training machine learning on its data (`DATA.md`). Recorded as RESEARCH_DESIGN
  Deviation 11, made after every result was known.
- **Configs:** `features.treasury_spreads` replaces `features.fred`; the old key now stops with
  an explanation. New `build_tag`: own processed and results folders, so a second build of the
  same prices never overwrites the first.
- **`alphalab ingest --levels-from SNAPSHOT`:** copies the stored VIX into a new feature
  snapshot instead of downloading it again.
- **Re-run on the development sample** (exploratory): `RESULTS_LOG.md`. The v1.0.0 results,
  the lockbox included, are untouched. The dashboard labels the re-run as exploratory.
- **Exact reproduction ended with a macOS update** (found by the re-run's control check):
  GARCH-type and HAR forecasts differ slightly from v1.0.0 (LIMITATIONS #14).

## v1.0.0 (2026-11-12)

First public release (Milestone 18). Package version 1.0.0 (was 0.2.0.dev0).

- **MIT License** added (code and documentation; third-party data excluded).
- **Report PDF** (`docs/AlphaLab-Risk_Report.pdf`) and dashboard screenshots
  (`docs/images/`) committed.
- **`RUN_SUMMARY.md`** marked as a historical log; its open issues are superseded.

- **Report v2** (`REPORT.md`, 2026-11-12): every claim labelled by evidence strength;
  significance claims based on Diebold–Mariano, MCS and the stress regression withdrawn;
  figures; PDF export (`python -m alphalab.report_pdf`).
- **Backtest calibration study** (Milestone 16, RESEARCH_DESIGN Addition 10): frozen size
  simulations; DM, MCS, stress regression, Z2 and most McNeil–Frey cells unsupported;
  Christoffersen CC supported in every simulated design (P2/P3 lengths provisional). Classification in `EVIDENCE_STATUS.md`.
- **ES regression backtest retired** (Addition 9, amendments 1–11): esreg port validated, but
  the bootstrap failed its size check under dependence; estimates kept as diagnostics.
- **Dashboard**: evidence-status notes next to every p-value and on the lockbox verdict.
- **Reproducibility**: fresh-clone check repeated; a test-isolation defect fixed (the
  dashboard test left `__main__` replaced, which made later process-pool tests fail in a clone
  without saved results); `DATA.md` documents data sources, terms and how to obtain them.
- **README** rewritten for external readers.

## v0.9 (2026-11-07, untagged): lockbox opened

- Lockbox protocol pushed (`dc8af86`), lockbox run once for P1, P2 and P3 (`9925df7`):
  NOT REPLICATED under the pre-stated rule.
- Dependency lock (`requirements-lock.txt`) after a clean-clone check found `quantile-forest`
  1.5.0 changed results.
- Post-lockbox, development-only additions: DQ test, Acerbi–Székely Z2 (Clarification 7),
  ten-day horizon table (Clarification 8), Streamlit dashboard.

## v0.5 (2026-11-06, untagged): development study

- Design frozen at `prereg-v1` (`46c21ea`); GARCH family and FHS; ML models (Deviation 3);
  stress analysis (Clarification 4); interpretability criteria (Clarification 5); robustness
  on P2, P3 and a rolling window (Clarification 6).

## v0.1-equity-research (tag)

- The original AlphaLab equity-research platform (data pipeline, returns, calendar,
  look-ahead checks), reused unchanged by AlphaLab-Risk.
