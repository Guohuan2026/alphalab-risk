# Results log

A dated record of every result **looked at**, in order. It documents what was known when
each design decision was made. That matters for credibility: results seen before the design
freeze (`prereg-v1`) could have influenced it. Lockbox results (targets from 2023-01-01) are
logged only once, at the end.

---

## 2026-11-06 — Baselines, P1 (SPY), development sample, before `prereg-v1`

Setup: expanding window, min 1,000 sessions, refit every 21; origins 1997-01-14 →
2022-12-29 (6,535 one-day forecasts per model); code at commit after `8220717`.

| Model | α | Hit rate | Kupiec p | Christoffersen IND p | CC p |
|---|---|---|---|---|---|
| HS-250 | 1% | 1.56% | 2.5e-05 | 2.9e-05 | 2.2e-08 |
| HS-250 | 5% | 5.71% | 0.010 | 3.3e-09 | 9.3e-10 |
| HS-500 | 1% | 1.65% | 1.3e-06 | 1.7e-07 | 9.1e-12 |
| HS-500 | 5% | 5.78% | 0.0045 | 1.8e-07 | 2.1e-08 |
| EWMA-normal | 1% | 2.08% | 1.7e-14 | 0.032 | 1.7e-14 |
| EWMA-normal | 2.5% | 3.64% | 3.0e-08 | 0.27 | 1.2e-07 |
| EWMA-normal | 5% | 5.95% | 0.00059 | 0.54 | 0.0023 |

Basel traffic light (1%, share of 250-day windows): HS-250 64% green / 7% red; HS-500 63% /
12%; EWMA 41% / 7%.

Reading: every baseline is rejected. HS is too slow (COVID, 2020-02-19 → 03-20: HS-500's
VaR rose only 2.65% → 4.50%, with 9 hits in 23 days). EWMA tracks volatility (independence
mostly not rejected) but its normal tails are too thin (2.1% hits at 1%). This matches the
behaviour on simulated GJR-GARCH-t data. These results were seen before the design freeze.
They do not change the pre-specified model list (GARCH-t, GJR-GARCH-t, FHS, ML), which was
written before any risk result existed (RESEARCH_DESIGN.md, commit `d935f1d`).

---

## 2026-11-06 — GARCH family, P1 (SPY), development sample, after `prereg-v1`

Same setup as above (6,535 forecasts per model, origins 1997-01-14 → 2022-12-29).
Pre-specified models; first results after the freeze.

| Model | α | Hit rate | Kupiec p | IND p | CC p |
|---|---|---|---|---|---|
| GARCH(1,1)-t | 1% | 1.48% | 0.00024 | 0.25 | 0.00061 |
| GARCH(1,1)-t | 5% | 6.53% | 5.2e-08 | 0.67 | 3.3e-07 |
| GJR-GARCH-t | 1% | 1.39% | 0.0026 | 0.18 | 0.0044 |
| GJR-GARCH-t | 2.5% | 3.52% | 6.4e-07 | 0.97 | 4.2e-06 |
| GJR-GARCH-t | 5% | 6.12% | 5.8e-05 | 0.92 | 0.00030 |
| **FHS (GJR)** | 1% | 1.13% | 0.29 | 0.27 | **0.32** |
| **FHS (GJR)** | 2.5% | 2.86% | 0.067 | 0.53 | **0.15** |
| **FHS (GJR)** | 5% | 5.37% | 0.17 | 0.65 | **0.36** |

Reading:
- The GARCH family removes the clustering that sinks HS (independence no longer rejected).
- With symmetric Student-t tails, GARCH-t and GJR-t still over-hit at every level: SPY's
  losses are negatively skewed, which a symmetric t cannot place.
- FHS, with the same GJR volatility and empirical residual tails, is the **first model not
  rejected at any level**. It is now the benchmark the ML models must beat on *loss*, not
  only on coverage.
- GJR parameter paths (312 monthly refits): α ≈ 0 (median 0.000), so positive returns
  barely move volatility; γ 0.06–0.21, rising from about 0.10 (1997) to 0.20 (2020–22);
  ν 4.8–8.5; persistence about 0.99.
- Plain GARCH-t hit the stationarity boundary (α + β = 1.00000, with the optimiser
  converged) in 13 of 312 refits (2001–2003, Oct–Nov 2008). By rule (see Deviations,
  clarification 1) those refits kept the previous parameters. GJR had 0 such cases: the
  leverage term absorbs what plain GARCH can only fit with infinite persistence.

Caveat: coverage tests have low power against wrong-but-adequate volatility. On simulated
data GARCH-t passed despite 4× the volatility error of GJR. "Not rejected" does not mean
best; the loss-based comparison (next step) decides that.

---

## 2026-11-06 — Loss-based comparison and ES backtests, P1 (SPY), development sample

Same 6,535 forecasts per model as above. FZ0 = joint (VaR, ES) loss; MCS at 90%
(2,000 block-bootstrap reps); McNeil–Frey with 10,000 bootstrap reps (so p = 9.999e-05
means p < 1/10,001).

**Mean FZ0 loss (lower = better) and Model Confidence Set**

| Model | α = 1% | α = 2.5% | α = 5% |
|---|---|---|---|
| HS-250 | −3.098 | −3.372 | −3.593 |
| HS-500 | −3.009 | −3.305 | −3.532 |
| EWMA-normal | −3.097 | −3.461 | −3.699 |
| GARCH-t | −3.294 (in MCS) | −3.527 | −3.721 |
| GJR-GARCH-t | −3.319 (in MCS) | −3.551 | −3.745 |
| **FHS-GJR** | **−3.338** (in MCS) | **−3.570** (MCS = {FHS}) | **−3.755** (MCS = {FHS}) |

**Diebold–Mariano, FZ0, other model vs FHS-GJR** (positive stat = FHS better)

| vs FHS | α = 1% | α = 2.5% | α = 5% |
|---|---|---|---|
| GJR-t | 1.69 (p 0.091) | 2.63 (p 0.009) | 2.29 (p 0.022) |
| GARCH-t | 1.67 (p 0.094) | 2.59 (p 0.010) | 3.11 (p 0.002) |
| EWMA | 3.84 (p 0.0001) | 3.74 (p 0.0002) | 3.53 (p 0.0004) |
| HS-250 | 2.77 (p 0.006) | 3.74 (p 0.0002) | 4.38 (p < 0.0001) |

**McNeil–Frey ES test** (severity = realised mean tail loss / forecast ES; 1 = right):
EWMA 1.12–1.18 (p < 0.0001 at every α); HS-250 1.06–1.10 (p 0.004–0.023); GARCH-t,
GJR-t and FHS 0.97–1.02 (raw p ≥ 0.17). Standardised version: GJR-t rejected at 5%
(p = 0.010), GARCH-t borderline (p = 0.035), FHS not rejected (p ≥ 0.24).

Reading:
- FHS-GJR is the econometric benchmark on every criterion: coverage, ES, FZ0, MCS.
- At 1% the data cannot separate FHS from the t-tail GARCH models (DM p ≈ 0.09; all three
  in the MCS). Few tail events means low power, as anticipated in RESEARCH_DESIGN §4.
- Normal tails (EWMA) understate ES most: realised tail losses are 14% above forecast at
  the FRTB level (2.5%).
- Bar for the ML models (H2a): beat FHS-GJR on FZ0 and enter or displace it in the MCS.

---

## 2026-11-06 — Linear benchmarks (HAR-FHS, linear QR), P1 (SPY), development sample

**Plain linear QR failed (finding; led to Deviation 2).** On the 17 features it gave 27 of
6,535 forecasts with VaR ≤ 0 (worst 5% VaR −25.9%, the day after the 1997-10-27 crash, when
features were 4–9 sd from their training mean). Collinear features (Parkinson vs
Garman–Klass: standardised 1% coefficients −0.0147 and +0.0134) offset each other until
an unusual day breaks the offset. Clipping features to their training range left 13 invalid
days (incl. Lehman, 2008-09-15). Tuned lasso QR (`linqr_l1`) left 4, all in 1998–99
(λ = 0.001 chosen in most years, zeroing 6–12 of 17 features; weak λ in the first years when
the tuning sample is smallest). A 1 bp floor handles those 4.

Reproducibility check: re-running all models gave **bit-identical** forecasts for HS-250,
HS-500, EWMA, GARCH-t, GJR-t, FHS-GJR and HAR-FHS; the floor touched only the 4
`linqr_l1` days.

| Model | α | Hit rate | CC p | ES severity (p) | Mean FZ0 | FZ0 rank (of 8) | In MCS |
|---|---|---|---|---|---|---|---|
| FHS-GJR | 1% | 1.13% | 0.32 | 0.99 (0.61) | −3.338 | 1 | yes |
| HAR-FHS | 1% | 1.29% | <0.001 | 1.00 (0.54) | −3.309 | 4 | yes |
| linqr_l1 | 1% | 1.65% | <0.001 | 0.99 (0.70) | −3.317 | 3 | yes |
| FHS-GJR | 2.5% | 2.86% | 0.15 | 0.97 (0.89) | −3.570 | 1 | yes |
| HAR-FHS | 2.5% | 2.98% | 0.014 | 1.00 (0.54) | −3.523 | 4 | no |
| linqr_l1 | 2.5% | 3.55% | <0.001 | 1.03 (0.062) | −3.517 | 5 | yes (p 0.14) |
| FHS-GJR | 5% | 5.37% | 0.36 | 0.98 (0.88) | −3.755 | 1 | yes (alone) |
| HAR-FHS | 5% | 5.81% | 0.012 | 0.99 (0.66) | −3.702 | 4 | no |
| linqr_l1 | 5% | 6.63% | <0.001 | 1.05 (0.004) | −3.574 | 7 | no (p 0.09) |

DM (FZ0), FHS-GJR vs: HAR-FHS p = 0.40 / 0.016 / 0.0001 (1% / 2.5% / 5%); linqr_l1
p = 0.66 / 0.15 / 0.22.

**Sensitivity to the floor.** `linqr_l1`'s 5% mean FZ0 is dominated by ONE floored day,
1999-01-06 (FZ0 = 951.7: a 1 bp VaR forecast followed by a real loss). Excluding the 4
floored days, its mean FZ0 is −3.334 / −3.547 / −3.730, still behind FHS-GJR at every
level. That one day is also why DM cannot separate linqr_l1 from FHS at 5% despite the large
mean gap: one extreme loss inflates the variance. The floor rule was fixed before these
numbers were seen; the headline uses it as computed.

Reading: neither linear benchmark beats FHS-GJR. The linear control over-hits at every
level (1.65% at 1%). FHS-GJR remains the sole MCS member at 5%. These are the bars for the
ML models in the next step: beat FHS-GJR (H2a) and beat `linqr_l1` (H2b).

---

## 2026-11-06 — Machine-learning models, P1 (SPY), development sample (main H2 evidence)

Specification fixed and committed before any ML fit (Deviation 3, commit `2773c4f`). All
11 models on the same 6,535 origins (1997-01-14 → 2022-12-29). The 8 earlier models
reproduced **bit-identically**. Floored forecasts: only `linqr_l1` (4). ML refit and
re-tune yearly (26 refits).

**FZ0 rank (of 11) and MCS membership**

| Model | α = 1% | α = 2.5% | α = 5% |
|---|---|---|---|
| FHS-GJR | **1** (MCS) | **1** (MCS) | 2 (MCS) |
| ML-vol + FHS | 2 (MCS) | 2 (MCS) | **1** (MCS) |
| GJR-t | 3 (MCS) | 3 | 3 |
| linqr_l1 (control) | 4 (MCS) | 6 (MCS) | 10 (MCS, p 0.27) |
| HAR-FHS | 5 (MCS) | 5 | 5 |
| QRF | 9 | 8 | 7 |
| Gradient boosting | 10 | 9 | 8 |

**Calibration of the ML models** (hit rate; McNeil–Frey severity)

| Model | 1% | 2.5% | 5% | ES severity at 2.5% |
|---|---|---|---|---|
| ML-vol + FHS | 1.45% (CC p 0.0001) | 3.05% (p 0.008) | 5.91% (p < 0.001) | 1.05 (p 0.024) |
| QRF | 1.76% | 3.40% | 6.06% | 1.10 (p 0.0006) |
| Gradient boosting | **2.92%** | **5.31%** | **8.28%** | 1.09 (p 0.0004) |
| FHS-GJR (reference) | 1.13% (p 0.32) | 2.86% (p 0.15) | 5.37% (p 0.36) | 0.97 (p 0.89) |

**Diebold–Mariano (FZ0)**
- FHS-GJR vs QRF: FHS better at every level (p = 0.009, 0.003, 0.0007).
- FHS-GJR vs GBQ: FHS better (p = 0.003, 0.0005, 0.0002).
- FHS-GJR vs ML-vol: no difference (p = 0.82, 0.79, 0.95).
- `linqr_l1` vs QRF and GBQ: the **linear control is better** at 1% (p = 0.004, 0.0006)
  and 2.5% (p = 0.036, 0.005); no difference at 5%.
- `linqr_l1` vs ML-vol: no difference (p = 0.85, 0.19, 0.22).

**Tuning choices** (26 yearly refits): QRF leaf 50 in 17 years; GBQ the smallest trees
(7 leaves) in 25; ML-vol leaf 50 in 15; lasso λ = 0.001 in 20. The data favoured simple
configurations.

**Reading, against the pre-registered hypotheses (development sample only):**
- **H2a (ML beats the best econometric model): not supported.** No ML model has
  significantly lower FZ0 than FHS-GJR. The best ML model, the hybrid, is statistically
  tied with it (DM p ≥ 0.79; both in the MCS at every level) but is worse calibrated
  (rejected by CC at every level; ES severity 1.05).
- **H2b (gains come from non-linearity): not supported, and partly reversed.** The two
  direct-quantile ML models are significantly **worse** than the linear control at 1% and
  2.5%. Where ML helps at all (the hybrid), it is in modelling *volatility*, not the tail
  directly.
- **Why direct-quantile ML fails in the tail:** with only ~10–84 training observations below
  the 1% quantile (training windows of 1,000–8,400 days), trees cannot learn the extreme tail. Gradient boosting's 1% VaR is
  breached 2.9× as often as it should be, and both understate ES by about 10%. This is
  the "few tail points" weakness anticipated in RESEARCH_DESIGN §5; the hybrid design
  (ML for scale, residuals for the tail) is the one that works.
- Stress-period analysis (H3) and interpretability (H4) come next. The lockbox remains closed.

---

## 2026-11-06 — Stress analysis (H3), P1 (SPY), development sample

Rules fixed and committed before any stress statistic (Clarification 4, commit `a65c036`).
Regimes by target date: 8 episodes pooled = 1,604 days (calm 4,931); VIX at origin > 30 =
688 days. Power: at 1%, 16.0 expected hits in the episodes and 6.9 when VIX > 30 (thin);
at 5%, 80.2 and 34.4.

**Hit rates by regime**

| Model | 1% calm | 1% episodes | 1% VIX>30 | 5% calm | 5% episodes | 5% VIX>30 |
|---|---|---|---|---|---|---|
| FHS-GJR | 1.05% | **1.37%** | **1.02%** | 4.77% | 7.23% | **4.07%** |
| GJR-t | 1.30% | 1.68% | 1.02% | 5.54% | 7.92% | 5.23% |
| ML-vol + FHS | 1.05% | 2.68% | 3.05% | 5.01% | 8.67% | 7.99% |
| linqr_l1 | 1.01% | 3.62% | 3.20% | 5.37% | 10.47% | 8.14% |
| QRF | 1.03% | 3.99% | 5.38% | 4.70% | 10.22% | 10.76% |
| Gradient boosting | 2.21% | 5.11% | 5.52% | 7.00% | 12.22% | 13.52% |
| HS-250 | 0.75% | 4.05% | 4.07% | 4.06% | 10.79% | 10.61% |
| EWMA | 1.89% | 2.68% | 1.74% | 5.21% | 8.23% | 5.67% |

**Loss-differential regressions vs FHS-GJR** (FZ0; d = a + b·episode + e, HAC).
a = difference in calm periods, b = additional difference in stress; positive = worse than FHS.

| Model | α | a (p) | b (p) |
|---|---|---|---|
| ML-vol + FHS | 1% | **−0.105 (0.0015)** | **+0.477 (0.015)** |
| ML-vol + FHS | 2.5% | **−0.067 (0.0008)** | **+0.306 (0.008)** |
| ML-vol + FHS | 5% | **−0.050 (0.0002)** | **+0.197 (0.013)** |
| QRF | 2.5% | +0.041 (0.23) | +0.434 (0.010) |
| Gradient boosting | 2.5% | +0.046 (0.18) | +0.554 (0.002) |
| linqr_l1 | 2.5% | −0.013 (0.76) | +0.268 (0.002) |
| GJR-t | 2.5% | +0.011 (0.15) | +0.030 (0.094) |

**MCS within stress:** pooled episodes at 2.5% and 5% = {FHS-GJR} alone; at 1% {FHS-GJR,
GJR-t, ML-vol, HAR}. VIX > 30 at 1% and 2.5%: large sets (too few hits to separate models).

**Reaction speed** (66 events = the 1% largest daily losses; VaR_1% relative to 5 sessions
before; k = 1 is the first forecast after the loss):

| Model | k = 1 | k = 5 | Days to 1.5× |
|---|---|---|---|
| GJR-t / FHS-GJR | 1.67 | 1.63 | 1 |
| GARCH-t | 1.42 | 1.53 | 4 |
| HAR-FHS | 1.41 | 1.60 | 3 |
| EWMA | 1.37 | 1.50 | 5 |
| ML-vol + FHS | 1.38 | 1.37 | never |
| linqr_l1 | 1.28 | 1.37 | never |
| Gradient boosting / QRF | 1.29 / 1.23 | 1.32 / 1.25 | never |
| HS-250 / HS-500 | 1.16 / 1.08 | 1.23 / 1.11 | never |

**Reading (H3: supported; relative performance does change in stress):**
- FHS-GJR is the only model whose calibration survives stress (1.37% at 1% in the
  episodes; 1.02% when VIX > 30), and the sole MCS member in the episodes at 2.5% and 5%.
- The ML hybrid's full-sample tie with FHS-GJR is **two opposite, significant effects**:
  better in calm markets (p ≤ 0.0015 at every α) and worse in crises (p ≤ 0.015). It is a
  calm-weather model.
- Every feature-based model, linear or ML, loses ground in stress (b > 0, p ≤ 0.01 at
  2.5%). The common cause is reaction speed. GARCH-family VaR jumps 67% the day after a
  large loss; the tree models move 23–29% and never reach 1.5×, because a tree cannot
  forecast beyond the range of training outcomes in its leaves. GJR-t's shift is small
  (p = 0.09).
- Practical message for a risk team: an ML scale model may be worth using in calm regimes,
  but an econometric model must govern in stress, e.g. a regime switch on VIX or a
  max(ML, GARCH) rule. That rule is a hypothesis for future work, not tested here (it
  would be a post-hoc model).

---

## 2026-11-06 — Interpretability (H4), P1 (SPY), development sample

Criteria fixed and committed before any importance value (Clarification 5, commit
`2bb1d58`). 26 yearly refits per model; permutation importance on each validation window
(5 repeats); TreeSHAP for every out-of-sample forecast of `mlvol_fhs` and `gbq` (1%).

**Same models as the forecasts?** `mlvol_fhs`: the SHAP-implied VaR equals the saved
forecasts on 100% of 6,535 days (max difference 2e-16). `gbq`: identical on only **34%** of
days. On the other 66% the separately fitted per-level quantile models crossed and the
sorting fix changed the reported 1% VaR (by up to 1.0 percentage point). SHAP explains
boosting's raw 1% model, not its reported VaR on those days.

**Pre-registered criteria**

| Model | C1 top-3 vol/VIX | C2 economic sign | C3 stability ≥ 0.6 | H4 |
|---|---|---|---|---|
| ML-vol + FHS | ✅ vix, gk_5, gk_1 | ❌ 9/11 positive (abs_ret −0.56, rv_1 −0.28) | ❌ 0.544 | not supported |
| QRF | ✅ gk_5, vix, pk_1 | n/a (no SHAP) | ❌ 0.348 | not supported |
| Gradient boosting | ❌ gk_5, vix, baa10y_chg_22 (credit) | ❌ 8/11 (abs_ret −0.56, rv_22 −0.17; rv_1 unused → undefined) | ✅ 0.691 | not supported |

(For boosting, `rv_1` is never used, so its SHAP values are all zero and the correlation is
undefined, counted as not positive per the rule. Excluding it would not change the result:
two negative signs remain.)

**What the models rely on.** Share of positive permutation importance: volatility 46–59%,
VIX 18–44%, credit 2–14%, other 9–14%. The hybrid relies most on VIX (vix + vix_chg_5 = 44%)
and range-based volatility (gk_5, gk_1). The return-based HAR features (rv_*) matter much
less than the range-based ones.

**Why ML fails in stress, shown directly (descriptive).** The hybrid's model used through
2008 (refit 2008-01-22) had seen VIX at most 45.7 in training. Its 1% VaR was 3.81% on
2008-09-12 (VIX 25.7) and 3.82% on 2008-10-10 (VIX 69.9), with identical SHAP
contributions: both days fall in the same leaves, so the forest is **saturated**. FHS-GJR
moved from 4.12% to 11.73%; QRF from 3.27% to 3.18%. In March 2020, after training on
2008 (max VIX 80.9), the hybrid reached 11.19% (FHS-GJR 19.81%). A tree model cannot
forecast a risk level outside the range of its training outcomes; GARCH extrapolates through
its recursion. This is the mechanism behind the H3 result.

**Reading:** H4 is **not supported** under the pre-stated all-three rule for any model.
The *direction* is economically sensible (VIX and range volatility dominate; VIX's
contribution rises with its level, correlation 0.79–0.87). But (i) SHAP signs for correlated
volatility features are not reliable (|r| gets a negative sign once range volatility is
included), and (ii) importance rankings shift a lot from year to year (median Spearman
0.35–0.69). For model validation, the explanations are suggestive, not stable enough to
govern a model.

---

## 2026-11-07 — Robustness: P2 (60/40), P3 (Canada), P1 rolling window

Specification committed before any of these forecasts (Clarification 6, commit `b7ab38d`).
P3 built with the 3 XIU.TO non-cash corrections (logged in the build manifest; remaining
warning: the 2001-09-11 partial TSX session). Same 11 models, same rules, dev sample only.

| Setting | Forecasts | FHS-GJR FZ0 rank (1/2.5/5%) | FHS-GJR CC p (1/2.5/5%) | RF-vol + FHS rank | QRF / GBQ ranks |
|---|---|---|---|---|---|
| **P1 SPY, expanding (main)** | 6,535 (1997–2022) | 1 / 1 / 2 | 0.32 / 0.15 / 0.36 | 2 / 2 / 1 | 9,8,7 / 10,9,8 |
| P2 60/40 balanced | 4,142 (2006–2022) | 1 / 1 / 1 | **0.027** / 0.36 / 0.27 | 6 / 7 / 7 | 10,9,8 / 11,11,10 |
| P3 XIU.TO (CAD) | 4,838 (2003–2022) | 1 / 1 / 1 | 0.15 / 0.46 / 0.86 | 5 / 3 / 3 | 8,9,9 / 9,8,8 |
| P1 rolling 1,000 | 6,535 (1997–2022) | 1 / 1 / 1 | 0.31 / 0.48 / 0.40 | 5 / 5 / 5 | 10,10,8 / 11,11,11 |

MCS (FZ0): FHS-GJR is in the MCS in every setting at every level; it is the **sole** member
at 2.5% and 5% in the rolling run, and at 2.5% in P2.

**Stress shift vs FHS-GJR** (episode dummy, FZ0, α = 2.5%; b > 0 = loses ground in stress):

| Model | P1 | P2 | P3 | P1 rolling |
|---|---|---|---|---|
| RF-vol + FHS | +0.31 (p 0.008) | +0.98 (0.006) | +0.27 (0.023) | +0.50 (0.020) |
| QRF | +0.43 (0.010) | +1.34 (0.003) | +0.60 (0.028) | +0.75 (0.009) |
| Gradient boosting | +0.55 (0.002) | +2.06 (0.0002) | +0.53 (0.003) | +1.16 (0.0006) |
| linqr_l1 | +0.27 (0.002) | +0.80 (0.002) | −0.06 (0.40) | +0.60 (0.002) |
| GJR-t | +0.03 (0.094) | +0.09 (0.002) | +0.06 (0.015) | +0.04 (0.087) |

**Calm-period difference, RF-vol vs FHS-GJR** (a < 0 = hybrid better in calm; α = 2.5%):
P1 −0.067 (p 0.0008); P2 −0.043 (p 0.046); P3 −0.006 (p 0.68); rolling −0.021 (p 0.31).

**Reading:**
- **Robust across all four settings:** FHS-GJR ranks first on FZ0 at 11 of 12
  (setting × α) cells and is always in the MCS. No ML model beats it (H2a not supported
  anywhere). Direct-quantile ML (QRF, boosting) is always in the bottom four. Every ML model
  loses ground in stress, significantly, in every setting (H3 supported everywhere).
- **Not robust (state as P1-specific):** the hybrid's significant calm-market advantage
  (P1 strong, P2 borderline, P3 and rolling absent). The "calm-weather model" reading holds
  for SPY with an expanding window only.
- **The rolling window hurts ML most** (1,000 training days, ~10 below the 1% quantile):
  QRF/boosting fall to ranks 10–11 and the lasso control needs 5 floored forecasts. This is
  consistent with the "few tail points" mechanism.
- FHS-GJR's only coverage rejection is P2 at 1% (1.40% hits, p = 0.027): one rejection in
  12 cells, about what a 5% test produces by chance, but reported.

---

## 2026-11-07 — LOCKBOX PROTOCOL (written and pushed before any lockbox number exists)

- **What is frozen:** code, configs and model specifications at commit `2cba50d` (pushed to
  GitHub 2026-11-07 14:55 UTC). No model, grid, feature or rule may change because of the
  lockbox results.
- **Period:** targets 2023-01-01 → 2026-10-30 (~960 trading days). Raw snapshots were taken
  on 2026-11-06 and are unchanged (hash-verified at load).
- **Runs, each executed once:** P1 (headline), then P2 and P3 (robustness), with
  `alphalab forecast --include-lockbox` then `alphalab backtest --include-lockbox`. Models
  are refitted on their usual schedule through the lockbox, using only data available at
  each origin (as in a live deployment).
- **Integrity check:** the lockbox run also re-forecasts the development period. Those
  forecasts must be bit-identical to the saved development forecasts, proving nothing
  changed.
- **Reported, whatever the outcome:** coverage, ES test, FZ0 ranks, MCS and DM, as in the
  development sample. **Power warning, stated in advance:** about 9.6 expected hits at 1%
  and 48 at 5%, so the lockbox can confirm or contradict the *direction* of the main
  findings but cannot by itself establish small differences.
- **Pre-stated reading:** the main findings (FHS-GJR ≥ every ML model on FZ0; direct-quantile
  ML worst) are *consistent* with the lockbox if FHS-GJR is in the lockbox MCS at 2.5% and
  5% and neither QRF nor GBQ has lower mean FZ0 than FHS-GJR. Otherwise they are reported as
  *not replicated*.
- **Not done:** no stress-episode analysis inside the lockbox. Clarification 4 defined no
  lockbox episodes (e.g. the April 2025 tariff shock), and defining one now would be post hoc.

---

## 2026-11-07 — LOCKBOX RESULTS (opened once; protocol `dc8af86`, pushed 15:28 UTC)

Runs: P1, P2, P3 with `--include-lockbox`, frozen code `2cba50d` + protocol commit.
**Integrity: for all three portfolios, the development-period forecasts in the lockbox run
are bit-identical to the saved development forecasts.** ~961 lockbox forecasts per model
(targets 2023-01-03 → 2026-10-30); no floored forecasts.

**Pre-stated rule** (FHS-GJR in MCS at 2.5% and 5%, AND neither QRF nor GBQ has lower mean
FZ0): **NOT REPLICATED in P1, P2 or P3.** GBQ has lower mean FZ0 than FHS-GJR in all three;
QRF does in P1 and P2. FHS-GJR is in the MCS at 2.5% and 5% in P1 and P3, but not at 2.5% in P2.

**P1 (headline), FZ0 rank of 11 and MCS:**

| Model | 1% rank | 2.5% rank | 5% rank | Hit rates (1 / 2.5 / 5%) |
|---|---|---|---|---|
| linqr_l1 (control) | 1 | 1 | 1 | 0.73% / 1.56% / 4.37% |
| Gradient boosting | 3 | 2 | 2 | 1.35% / 2.50% / 5.20% |
| ML-vol + FHS | 2 | 3 | 3 | 1.14% / 2.50% / 4.16% |
| QRF | 7 | 4 | 4 | 0.83% / 1.56% / 3.95% |
| FHS-GJR | 5 (MCS) | 6 (MCS) | 5 (MCS) | **1.04% / 1.98% / 4.79%** (CC p 0.89 / 0.37 / 0.63) |
| GJR-t | 6 | 7 | 7 | 1.56% / 2.71% / 6.14% |
| EWMA, HS | 9–11 | 9–11 | 9–11 | |

DM (FZ0), FHS-GJR vs: linqr_l1 p = 0.12 / **0.037** / 0.081 (the control is better at 2.5%);
GBQ p = 0.65 / 0.11 / 0.15; ML-vol p = 0.25 / 0.13 / 0.065; QRF p = 0.50 / 0.57 / 0.16.
On P1 the ML models are better on average but **not significantly**, with ~10–48 expected
hits.

**P2:** GBQ / ML-vol / linqr_l1 rank 1–3; FHS-GJR 5–6 (outside the MCS at 2.5%). ML better
than FHS-GJR significantly in places (ML-vol p = 0.030 / 0.011 / 0.052; GBQ p = 0.015 at 1%).
**P3:** almost every model in the MCS; GBQ rank 1–2; FHS-GJR 3–5; the only significant DM is
FHS-GJR beating QRF at 5% (p = 0.022).

**Market conditions (descriptive):** lockbox mean VIX 17.4 vs 20.6 in development; VIX > 30
on 1.6% of days vs 10.5%; annualised SPY volatility 14.9% vs 19.9%; 4 days with |r| > 4% vs
86; worst day −5.85% (2025-04-04).

**Reading:**
1. **The development-sample headline does not carry over to 2023–2026.** In the lockbox,
   feature-based models (the lasso control, boosting, the RF-volatility hybrid) have lower
   average FZ0 than FHS-GJR. On the headline portfolio the differences are not significant;
   on P2 some are.
2. **What did hold:** FHS-GJR stayed well calibrated in all three portfolios (P1 CC p ≥ 0.37)
   and remained in the MCS in 7 of 9 (portfolio × α) cells. HS and EWMA stayed near the
   bottom. Nothing in the pipeline changed (bit-identical development forecasts).
3. **A possible explanation, stated as post hoc and untested:** the lockbox was unusually
   calm (VIX > 30 on 1.6% of days), and the development sample found feature-based models
   *better in calm periods and worse in stress* (H3). The lockbox reversal is consistent with
   that pattern, but this reading was formed after seeing the result. Confirming it would need
   a new pre-specified test on new data. The lockbox itself contains almost no stress (one
   episode, April 2025), so it cannot test stress robustness.
4. **Implication for the overall conclusion:** "econometric models dominate" is
   regime-dependent, not a general law. The defensible statement is: FHS-GJR is the most
   *robust* choice (calibrated in every period and portfolio, and best in stress), while
   feature-based ML can have lower average loss in calm periods. Which is better depends on
   how much weight the user puts on stress performance.

---

## 2026-11-07 — Clean-clone reproducibility check

1. **First clone** (commit `f3ae5cc`, fresh environment): 1 test failed. The fresh install
   got `quantile-forest` 1.5.0 instead of 1.4.2, and QRF quantiles moved materially even with
   identical settings (LIMITATIONS #14). Fix: `requirements-lock.txt` with the exact versions
   behind every logged result, installed by `scripts/setup_mac.sh`; QRF settings made
   explicit (commit `69e8a1c`). No result changed.
2. **Second clone** (commit `69e8a1c`, fresh isolated environment, documented setup only):
   254 tests passed, lint clean, live Yahoo tests passed. P1 rebuilt end-to-end from the
   original raw snapshots (prices `20261106T222941Z_e325d363`, features
   `20261106T222947Z_d0d2e72e`): **all 11 models' 6,535 forecasts and all four backtest
   tables are bit-identical to the logged results.**

Lesson for the write-up: without the lock file the project was *not* reproducible one day
later. Reproducibility needs locked data (snapshots), locked code (git) **and** a locked
environment.

---

## 2026-11-07 — Engle–Manganelli DQ test (supplementary, development samples only)

The DQ test was in the pre-registered evaluation list (RESEARCH_DESIGN §7) but had not been
implemented; it was added after the lockbox was opened. It is therefore reported for the
**development samples only**. Computing it on the lockbox now would be an analysis added
after seeing those results, and the lockbox tables were left untouched (md5-verified). The
existing development tables were re-generated and are byte-identical; DQ is a new table
(`backtest_dq.csv`). Specification: Hit_t − α on a constant, 4 lags and VaR_t; χ²(6).
Validated on simulated data: correct size under H0 (~5%), and it rejects a model whose
breaches depend on the VaR level that Kupiec and Christoffersen both pass.

**Rejections at 5% (of 12 portfolio × α cells: P1, P2, P3, P1 rolling × 3 levels):**
FHS-GJR 8; HAR-FHS 11; every other model 12.

**P1 DQ p-values:** FHS-GJR 0.019 / 0.002 / 0.011 (1 / 2.5 / 5%); all other models < 0.0001.

**Why FHS-GJR is rejected** (P1): the lag terms are not significant at 1% and 2.5% (p = 0.23,
0.15); the VaR term is (p = 0.002, 0.0009, 0.023). Breach rate when VaR is below vs above its
median: 1.50% vs 0.76% at 1%; 3.46% vs 2.26% at 2.5%; 5.79% vs 4.96% at 5%. FHS-GJR is right
on average but too aggressive in calm periods and too conservative in volatile ones.

**Reading:** this qualifies H1 for FHS-GJR. It is the best-calibrated model (the only one
passing Kupiec and Christoffersen everywhere, and the least rejected by DQ), but not perfectly
calibrated conditional on the volatility level. Its calm-period weakness mirrors H3. This
interpretation links two development-sample results and does not use the lockbox.

---

## 2026-11-08 — Acerbi–Szekely Z2 ES test (supplementary, development samples only)

Specification committed first (Clarification 7, `e81e33d`). Same protocol as DQ: added after
the lockbox was opened, so development samples only. Re-running the development backtests
left all 32 existing tables (development and lockbox) byte-identical (md5); Z2 is a new
table (`backtest_z2.csv`). Validation on simulated data: size ≈ 5% under H0; power ≈ 0.83
against ES 20% too small (McNeil–Frey 1.00). The first version of the power test asserted
rejection on one draw and failed (p = 0.09); it was restated as a replicated property after
measuring the power. The test itself was not changed.

**P1 Z2 (p-value), 1 / 2.5 / 5%:**

| Model | 1% | 2.5% | 5% |
|---|---|---|---|
| FHS-GJR | −0.155 (0.114) | −0.146 (0.037) | −0.088 (0.059) |
| HAR-FHS | −0.303 (0.012) | −0.215 (0.004) | −0.180 (0.001) |
| RF-vol FHS | −0.502 (<0.001) | −0.273 (0.001) | −0.216 (<0.001) |
| GJR-t | −0.466 (<0.001) | −0.443 (<0.001) | −0.283 (<0.001) |
| QRF | −1.077 (<0.001) | −0.517 (<0.001) | −0.322 (<0.001) |
| EWMA | −1.507 (<0.001) | −0.713 (<0.001) | −0.370 (<0.001) |
| GB quantile | −2.126 (<0.001) | −1.305 (<0.001) | −0.846 (<0.001) |

Every model has Z2 < 0 on P1: risk is understated on average by all of them.

**Rejections at 5% (of 12 cells: P1, P2, P3, P1 rolling × 3 levels):** FHS-GJR 3 (P1 2.5%,
P2 1% and 2.5%); HAR-FHS 9; lasso QR 9; QRF 10; every other model 12. For comparison,
McNeil–Frey rejects FHS-GJR 2, HAR-FHS 2, GJR-t 6, GARCH-t 7, HS500 7, lasso QR 7, RF-vol
FHS 8, GB quantile 11, EWMA, HS250 and QRF 12.

**Reading:** consistent with the main results. FHS-GJR has the best ES as well as the best
VaR calibration; the direct-quantile ML models (QRF, GB quantile) are among the worst on Z2,
as on FZ0 in the deep tail. No headline conclusion changes.

---

## 2026-11-08 — CI: cross-platform QRF difference (test fix, no result changed)

The second GitHub Actions run failed `test_ml_between_truth_and_hs[qrf]` (the first run had
passed the same code). On simulated data, HS's FZ0 matched the Mac exactly (−3.67674), but
the small test QRF scored −3.657 on Linux against −3.688 on the Mac; it had beaten HS by only
0.011 locally. QRF is deterministic on one machine (identical output for n_jobs 1, 4 and all
cores, and across repeated fits). The test now asserts QRF is not materially worse than HS;
the other models keep the strict assertion. LIMITATIONS #14 records that bit-identical
reproduction holds on the original Mac setup, not across platforms.

---

## 2026-11-08 — Ten-day horizon, descriptive (development samples only)

Specification committed first (Clarification 8, `e53085d`; the publish script gives every
commit the generic message "chore: validated AlphaLab development update"). Forecasts:
saved 1-day VaR/ES × √10; outcome: compounded 10-day loss; non-overlapping windows ending
before the lockbox. Running it left all 87 existing result files byte-identical (md5); new
file `horizon10.csv` per run. Windows: P1 and P1 rolling 653 (1997-01-14 → 2022-12-22),
P2 414, P3 483. Two of my own test expectations were wrong before the first run (a list
type error in a test, and a window-count bound of > 30 where ~26 is correct for the small
synthetic run); both were fixed in the tests, not in the code.

**P1 breaches (expected 6.5 / 16.3 / 32.7 at 1 / 2.5 / 5%):**

| Model | 1% | 2.5% | 5% | FZ0 rank (1 / 2.5 / 5%) |
|---|---|---|---|---|
| FHS-GJR | 7 | 16 | 32 | 4 / 4 / 4 |
| HAR-FHS | 8 | 15 | 29 | 2 / 1 / 1 |
| Lasso QR | 6 | 22 | 39 | 1 / 2 / 3 |
| GARCH-t | 9 | 19 | 40 | 3 / 3 / 2 |
| RF-vol FHS | 7 | 19 | 35 | 6 / 6 / 5 |
| EWMA | 11 | 18 | 32 | 9 / 7 / 6 |
| QRF | 10 | 20 | 39 | 11 / 8 / 8 |
| GB quantile | 19 | 30 | 49 | 10 / 11 / 9 |

**Across 12 cells** (P1, P2, P3, P1 rolling × 3 levels), mean |log(breaches/expected)|:
FHS-GJR 0.18, HAR-FHS 0.19, RF-vol FHS 0.25, HS500 0.26, HS250 0.26, QRF 0.29, EWMA 0.31,
GJR-t 0.33, GARCH-t 0.35, lasso QR 0.38, GB quantile 0.76. FZ0 rank at 2.5%: HAR-FHS 1st on
P1, P1 rolling and P2 (4th on P3); FHS-GJR 2nd–5th; GB quantile 8th–11th.

**Reading (descriptive):** at 1%, √10 scaling understates 10-day risk: breaches exceed the
expected count in 41 of 44 model × setting cells (median ratio 1.68), most for P2 and P3 (ratios up to 3.4, from 4–5 expected breaches). FHS-GJR
keeps the best calibration at 10 days; the 10-day FZ0 order among the top models is
different from the 1-day one (HAR-FHS and the lasso control ahead of FHS-GJR), but with
414–653 windows these differences are not tested and support no conclusion. The daily
headline (no ML model beats FHS-GJR) is not overturned: the direct-quantile ML models stay
near the bottom.


---

## 2026-11-10 — Bayer–Dimitriadis ESR backtest (exploratory, development samples only)

> **Superseded (same day) by the next entry.** The p-values below used a covariance
> estimator that over-rejected (found by a cross-check against the authors' R package); the
> point estimates (γ̂0, γ̂1) are unchanged. Kept for the record.

Specification committed first (Addition 9, `2a8ed66`), amended after one simulation and two
external code-review rounds and a cross-platform tie fix (found by CI), all before the
numbers below; they come from the final code (the commit that adds this entry). Not pre-registered
and added after the lockbox was opened, so exploratory and development samples only (no
lockbox ESR table exists). Re-running the development backtests left all 36 existing tables
(development and lockbox) byte-identical (`cmp`); ESR is a new table (`backtest_esr.csv`).
All 132 fits (11 models × 3 levels × 4 runs) succeeded for both versions.

Reading rule (Addition 9): the one-sided intercept test is the ESR result. It is
conservative in simulation (0.5–2.3% at nominal 5%), so non-rejection is weak evidence. Strict
ESR over-rejects a correct model (about 9–10.5% at nominal 5% for T = 5,000), so only very small
strict p-values are informative.

**P1 one-sided intercept ESR: γ̂0 in % (p-value), 1 / 2.5 / 5%** (γ̂0 < 0 = ES understated):

| Model | 1% | 2.5% | 5% |
|---|---|---|---|
| FHS-GJR | +0.190 (0.90) | +0.094 (0.88) | +0.042 (0.77) |
| HAR-FHS | −0.096 (0.27) | −0.104 (0.11) | −0.110 (0.030) |
| GJR-t | −0.130 (0.19) | −0.135 (0.045) | −0.139 (0.007) |
| GARCH-t | −0.132 (0.19) | −0.142 (0.046) | −0.164 (0.002) |
| HS-500 | −0.570 (0.012) | −0.345 (0.006) | −0.195 (0.012) |
| RF-vol FHS | −0.443 (0.009) | −0.283 (0.004) | −0.190 (0.003) |
| lasso QR | −0.464 (0.002) | −0.365 (<0.001) | −0.327 (<0.001) |
| HS-250, EWMA, QRF, GB quantile | all < 0, p < 0.001 | | |

**P1 strict ESR slope γ̂1 on the ES forecast (H0 = 1), 1 / 2.5 / 5%:** FHS-GJR 0.65 / 0.73 /
0.79 (strict p ≤ 0.0006); GARCH-t and GJR-t 0.72–0.85; HAR-FHS 0.74–0.91; HS-500 0.61–0.68;
EWMA 0.90–0.97; QRF 0.86–1.05; RF-vol FHS 1.03–1.11; lasso QR 1.22–1.24; GB quantile
1.44–1.78.

**Rejections at 5% (of 12 cells: P1, P2, P3, P1 rolling × 3 levels), intercept / strict:**
FHS-GJR 0 / 8; HAR-FHS 2 / 9; GJR-t 9 / 11; lasso QR 9 / 9; GARCH-t 10 / 12; EWMA, GB
quantile, HS-250, HS-500, RF-vol FHS and QRF 12 / 12.

**Reading:** the intercept test agrees with Z2 and McNeil–Frey: FHS-GJR is the only model
whose ES is never understated (γ̂0 > 0 in every P1 cell), HAR-FHS is next, and the
direct-quantile ML models and the baselines understate ES everywhere. The strict test adds
one new, tentative observation: for the GARCH-family and FHS models the slope is below 1, so
realised tail losses move less than one-for-one with the ES forecast (ES too high on
high-forecast days relative to low-forecast days). FHS-GJR's strict p-values are far
below what the measured over-size alone would produce, but the test is not calibrated, so
this is noted, not claimed. No headline conclusion changes.

---

## 2026-11-10 — ESR backtest, corrected covariance (supersedes the previous entry's p-values)

Why: the R reference implementation (esreg 0.6.3 / esback 0.3.1) was installed and run on the
same series. Point estimates agreed (|Δγ1| ≤ 0.0025); the covariance did not. Our empirical
outer-product meat made the strict test reject a correct model 21% of the time at T = 1,000
(9–10.5% at T = 5,000), whereas esreg's model-based meat has 2.7–8.7%. The covariance is now a
port of esreg's `vcovA` (Addition 9, amendment 4), which matches esreg to a median 0.5% once
esreg's own location-scale optimisation is run to convergence. Simulated size of the final
code: strict 2.5–7.3%, intercept 0–3%; power against ES 20% too small 97–100%. This
correction was made after the previous entry's values were logged; the trigger was the
reference check, not those values. Re-running the development backtests again left all 36
other tables byte-identical. All 132 fits succeeded; 5 used esreg's "ind" variance fallback.

**P1 one-sided intercept ESR: γ̂0 in % (p-value), 1 / 2.5 / 5%** (γ̂0 < 0 = ES understated):

| Model | 1% | 2.5% | 5% |
|---|---|---|---|
| FHS-GJR | +0.190 (0.68) | +0.094 (0.79) | +0.042 (0.72) |
| HAR-FHS | −0.096 (0.43) | −0.104 (0.23) | −0.110 (0.053) |
| GJR-t | −0.130 (0.37) | −0.135 (0.10) | −0.139 (0.022) |
| GARCH-t | −0.132 (0.37) | −0.142 (0.13) | −0.164 (0.008) |
| RF-vol FHS | −0.443 (0.12) | −0.283 (0.051) | −0.190 (0.015) |
| HS-500 | −0.570 (0.023) | −0.345 (0.042) | −0.195 (0.035) |
| lasso QR | −0.464 (0.023) | −0.365 (0.017) | −0.327 (0.008) |
| HS-250 | −0.764 (0.001) | −0.418 (0.025) | −0.235 (0.009) |
| EWMA, QRF, GB quantile | all < 0, p ≤ 0.009 | | |

**P1 strict ESR, slope γ̂1 (p-value), 1 / 2.5 / 5%:** FHS-GJR 0.65 (0.31) / 0.73 (0.065) /
0.79 (0.025); HAR-FHS 0.74 (0.12) / 0.84 (0.049) / 0.91 (0.036); GARCH-t and GJR-t 0.72–0.85
(p ≤ 0.015); RF-vol FHS 1.03–1.11 (0.011–0.085); every other model p ≤ 0.032.

**Rejections at 5% (of 12 cells: P1, P2, P3, P1 rolling × 3 levels), intercept / strict:**
FHS-GJR 0 / 3; HAR-FHS 0 / 5; GARCH-t, GJR-t and RF-vol FHS 6 / 11; HS-500 7 / 12; lasso QR
9 / 9; HS-250 11 / 12; EWMA, GB quantile and QRF 12 / 12. (Previous, superseded entry:
FHS-GJR 0 / 8, HAR-FHS 2 / 9, GJR-t 9 / 11, GARCH-t 10 / 12.)

**Reading:** the intercept-test ordering is unchanged and agrees with Z2 and McNeil–Frey:
FHS-GJR (γ̂0 > 0 everywhere on P1) and HAR-FHS are never rejected; the direct-quantile ML
models and the simple baselines understate ES nearly everywhere. With correctly sized p-values,
the previous entry's tentative observation weakens: the slopes below 1 for the GARCH family
remain significant at 5% in most cells, but for FHS-GJR only in 3 of 12. No headline
conclusion changes. Bootstrap p-values (Addition 9) have not been computed yet.

---

## 2026-11-10 — ESR scores are serially correlated: asymptotic p-values are descriptive

Before launching the bootstrap, the fitted one-sided-intercept ESR scores were tested for
autocorrelation (`alphalab esr-bootstrap --diagnose`, `backtest_esr_dependence.csv`, 132
development cells). Ljung–Box (10 lags) rejects at 1% in 81% of cells for the quantile
score and 98% for the ES score. Newey–West long-run / iid variance ratio of the ES score,
median by model: FHS-GJR 1.11, GJR-t 1.11, GARCH-t 1.42, HAR-FHS 1.52, EWMA 1.69, lasso QR
2.05, GB quantile 2.65, RF-vol FHS 2.73, HS-250 3.07, QRF 3.23, HS-500 3.55.

**Consequence for the previous entry:** its p-values assume no autocorrelation, so they are
too small. Roughly, the intercept t should be divided by √ratio: about ×0.95 for the GARCH
family (little change) but ×0.5–0.6 for HS-500, QRF and HS-250. The rejection counts are
upper bounds; the direction of each γ̂0 is unaffected. These p-values are now descriptive.
Calibrated p-values will come from the circular block bootstrap (Addition 9, amendment 5),
which replaced the iid bootstrap specified earlier today, before any bootstrap value existed.
The autocorrelation is itself evidence of misspecification for the models where it is large.

The tie-band fix (Codex review round 3) changed the saved ESR statistics by at most 1.5e−4
(relative); the logged tables were kept.

---

## 2026-11-10 (late) — ESR audit: P1 lasso QR ESR values are invalid

Codex review round 4 and our own audit found an inherited esreg defect: for P1 lasso QR (all
three levels) esreg's location-scale start puts a fitted sd at ~0, so the covariance, and
hence those cells' ESR Wald, t and p-values in the entries above, are not valid. They are
withdrawn (point estimates γ̂ are unaffected). This also explains most of the lasso-QR gap to
esreg reported earlier. All other cells are unaffected in the full sample. No bootstrap
p-value has been summarised yet (Addition 9, amendments 6–7 set the checks first).

---

## 2026-11-11 — ESR validation closed: inference retired (exploratory, development only)

Three attempts to give the ESR backtest valid p-values under serial dependence, each with its
gate written first:
1. **Robust location-scale starts** (amendment 9): pilot failure rate 0 of 2,600, but the
   start-invariance check failed in the dependence designs (24 of 285 samples). Cause: the
   auxiliary scale likelihood is unbounded, so fits can end at a zero-sd boundary. Audit:
   0 of 21,879 saved legacy draws affected outside lasso QR; 2,479 lasso draws were
   degenerate and had been saved as finite numbers (never counted; quarantined).
2. **Pre-registered scl_sp bootstrap:** unusable (22–32% boundary fits in designs B1/B2).
3. **esreg independence covariance** (amendment 10, primary variant misspec = FALSE; checked
   against R esreg to ≤ 1e-13 apart from the documented tie policy): no numerical failures,
   but at block 20 the 5% rejection rates were strict 5.6% / 11.7% / 25.4% and intercept
   3.5% / 8.5% / 16.6% in designs A / B1 / B2, against a pre-specified limit of 6.4%:
   **NO-GO**. Longer blocks reduce, but do not remove, the over-rejection.

**Decision (amendment 11, owner-approved):** ESR p-values and ESR-based GO/NO-GO are retired;
γ̂, Wald and t remain descriptive diagnostics (the dashboard now shows these, not p-values).
No ESR result above is held-out evidence. The other backtests were re-examined rather than
presumed valid: `docs/EVIDENCE_STATUS.md` (coverage and DQ supported; DM, MCS, H3 HAC,
McNeil–Frey and Z2 p-values provisional pending a calibration check; estimates unaffected).

---

## 2026-11-12 — Milestone 16: finite-sample calibration of the backtests (exploratory, simulation only)

Design frozen before running (RESEARCH_DESIGN Addition 10; Codex pre-run fixes 10(j);
commit `b47c95e`). R = 2,000, seed 20261112, T = 6,535 and 961, 4 low-priority cores,
10:11–11:29 EST. All cells complete, no lockbox access. Classification per test, length and
α in `docs/EVIDENCE_STATUS.md`; data in `data/results/calibration/`.

- **Diebold–Mariano, MCS and the H3 HAC regression: unsupported.** Size is correct with
  i.i.d. differentials (DM 4.1–5.1%, H3 5.2–6.0%), but a slowly mean-reverting component
  matched to the real FZ0 differentials' autocorrelation and long-run-variance ratios gives
  DM 13.9–50.1%, H3 9.3–30.2% and MCS false exclusions of 39–99% (nominal 5% / 10%). The
  pre-declared fallbacks (fixed-b DM; block-40 MCS) also fail. H3's fixed-b result was a
  diagnostic only (Codex pre-run review).
- **Coverage:** Christoffersen CC supported at every α and length; IND except lockbox-length
  5% (9.0%); Kupiec POF except lockbox-length 1% (7.0%, discreteness).
- **DQ:** supported at 5% (and 2.5% at T = 6,535); over-sized at 1% (7.8–11.1%).
- **McNeil–Frey:** unsupported in most cells (over-rejects with missed volatility at 2.5% and
  5%; no result in up to 37% of samples with ≈ 10 hits). **Z2:** unsupported (14–31% when
  volatility dynamics are misspecified).
- **Effect on the report:** every "significantly" based on DM, MCS or the H3 regression
  becomes descriptive. FHS-GJR's VaR conditional-coverage null is not rejected, and CC meets
  the size criterion (sparse-hit power limits; not a confirmation of calibration). At 5% DQ
  rejects all 11 models on P1 and P2 and 10 of 11 on P3 (FHS-GJR not rejected); its 1%
  rejections are descriptive; the lockbox "NOT REPLICATED" verdict is unchanged
  (it fails on mean-FZ0 ordering alone). Codex post-run review: classifications match the
  frozen rules.

---

## 2026-11-12 — Research report draft v2 (Milestone 17; no new results)

`docs/REPORT.md` rewritten with the Milestone 16 evidence labels. Every number was re-checked
against the saved result files. Corrections found by that check (no result changed; earlier
summaries were imprecise): FHS-GJR's conditional-coverage null **is rejected on P2 at 1%**
(p = 0.027), so it is not rejected in 11 of 12 development cells, not "every cell"; DQ does
**not** reject FHS-GJR on P3 at any level; the RF-vol hybrid's day-after VaR rise is 38%, not
in the 23–29% range of the other tree models; in the lockbox, FHS-GJR, gradient boosting,
the RF-vol hybrid, the lasso control and HAR-FHS all have 0 of 9 CC rejections.

---

## 2026-11-12 — Clean-clone reproducibility re-check (Milestone 18)

Fresh clone of `alphalab-risk` at `e349abd` from GitHub into an empty directory; new
environment (uv, Python 3.12.14) with `requirements-lock.txt` only. Results:
1. **Offline tests: 10 of 335 failed at first.** Cause: `streamlit.testing.AppTest` (in
   `test_dashboard.py`) replaces `sys.modules["__main__"]` with the dashboard script; process
   pools started later in the session (spawn start method) re-import `__main__` in every
   worker, so each worker re-ran the dashboard, and without saved results it stopped and the
   pool broke. Locally the saved results masked the defect. Fixed in the test (restore
   `__main__`; regression test added): 336 of 336 then passed in the clone. Lint clean;
   synthetic pipeline ran end to end. No research code or result was affected.
2. **P1 rebuilt from the original raw snapshots** (prices `20261106T222941Z_e325d363`,
   features `20261106T222947Z_d0d2e72e`; development sample only, lockbox not run) with
   `alphalab build`, `forecast` and `backtest` (15.5 min): **all 11 models' 71,885 forecasts
   and the coverage, loss, DM and ES backtest tables are byte-identical to the logged
   results.**
3. Not executed: the live Yahoo download steps of `scripts/setup_mac.sh` (live downloads need
   the owner's approval).

**Final-tree check (same day).** Fresh clone of `alphalab-risk` at `1219513` (CI run
43276195998: success), new uv environment with `requirements-lock.txt`: lint and format clean,
**341 of 341 offline tests passed**, `make synthetic` (ingest + build) completed, and the
dashboard launched and showed its "no results found" guidance (no saved results in a clone).

---

## 2026-12-24 — Re-run without FRED data (exploratory, development samples only)

**Why.** FRED's terms do not allow its data to be used to train machine learning, and four
models here were trained on two FRED series. The owner approved replacing them. Rules, checks and
reading were written first (RESEARCH_DESIGN Deviation 11), but **after all v1.0.0 results were
known**. Everything below is exploratory. The v1.0.0 results stay as published.

**Setup.** Term spread from the US Treasury; no credit spread; 15 features instead of 17. Same
prices and same stored VIX, models, grids, seeds, windows and tests. New feature snapshots:
`20261224T050933Z_49b4d0ca` (P1), `20261224T050928Z_72f3c59f` (P2), `20261224T050929Z_5f3bfa2d`
(P3). Results: folders ending in `_treasury`. Boosting ran on one thread; in test fits that gave
the same forecasts to the last bit as the default. The lockbox was not re-run.

**Check 1, the new spread: passed.** It equals the stored FRED spread on 8,459 of 8,460 common
days (P1), 6,085 of 6,085 (P2) and 6,769 of 6,770 (P3). The one difference is 0.10 on 1999-10-01.
The Treasury has no 3-month yield on three days in December 2008; the previous day's spread is used.

**Check 2, the seven models without features: failed as written; cause found.** They should have
repeated v1.0.0 exactly. HS-250, HS-500 and EWMA did, in all four settings. GARCH-t, GJR-GARCH-t,
FHS-GJR and HAR-FHS did not. Code, packages and returns are unchanged, and tonight's runs repeat
exactly. What changed is macOS (26.3.1 to 27.2.1 on 2026-12-02) and with it Apple's maths library,
which these four use for their fits and the other three do not. Noise in the 16th digit of the
returns moves the same models by similar amounts. The effect on scores is small: mean FZ0 moves
by at most 0.0016 (GARCH-t, rolling window), FHS-GJR's by at most 0.00002, and none of the 84
coverage verdicts changes. The cause is inferred, not proven (LIMITATIONS #14). The four feature
models were read only after this.

**Yardstick for luck (fixed before the four were read).** Each forest was refitted with another
random seed, and boosting with its inputs changed only in the 16th digit. "Luck, largest" is the
biggest resulting change in mean FZ0 for that model and setting. Changes larger than that are in
**bold**. The lasso has no such luck (it moves in the 13th digit).

Old = v1.0.0, new = re-run. Lower FZ0 is better.

**P1 SPY, expanding window (main)**

| Model | α | Mean FZ0, old → new | Change | Luck, largest | Rank | Hit rate | CC p | Gap to FHS-GJR |
|---|---|---|---|---|---|---|---|---|
| Lasso QR (control) | 1.0% | −3.3173 → −3.3437 | **−0.0264** | 0 | 4 → 1 | 1.65% → 1.51% | <0.001 → <0.001 | +0.0206 → −0.0058 |
| Lasso QR (control) | 2.5% | −3.5169 → −3.5532 | **−0.0363** | 0 | 6 → 3 | 3.55% → 3.60% | <0.001 → <0.001 | +0.0531 → +0.0168 |
| Lasso QR (control) | 5.0% | −3.5741 → −3.7358 | **−0.1616** | 0 | 10 → 4 | 6.63% → 6.53% | <0.001 → <0.001 | +0.1806 → +0.0189 |
| Quantile forest | 1.0% | −3.0567 → −3.1453 | **−0.0886** | 0.0265 | 9 → 7 | 1.76% → 1.55% | <0.001 → <0.001 | +0.2812 → +0.1926 |
| Quantile forest | 2.5% | −3.4223 → −3.4699 | **−0.0475** | 0.0265 | 8 → 7 | 3.40% → 3.44% | <0.001 → <0.001 | +0.1476 → +0.1001 |
| Quantile forest | 5.0% | −3.6481 → −3.6827 | **−0.0346** | 0.0265 | 7 → 8 | 6.06% → 6.46% | <0.001 → <0.001 | +0.1066 → +0.0720 |
| Gradient boosting | 1.0% | −3.0299 → −3.0884 | **−0.0584** | 0.0116 | 10 → 10 | 2.92% → 2.62% | <0.001 → <0.001 | +0.3080 → +0.2495 |
| Gradient boosting | 2.5% | −3.3879 → −3.4154 | **−0.0276** | 0.0116 | 9 → 9 | 5.31% → 4.94% | <0.001 → <0.001 | +0.1821 → +0.1545 |
| Gradient boosting | 5.0% | −3.6352 → −3.6697 | **−0.0345** | 0.0116 | 8 → 9 | 8.28% → 7.73% | <0.001 → <0.001 | +0.1195 → +0.0850 |
| RF-vol + FHS | 1.0% | −3.3258 → −3.3154 | **+0.0103** | 0.0089 | 2 → 4 | 1.45% → 1.50% | <0.001 → <0.001 | +0.0121 → +0.0225 |
| RF-vol + FHS | 2.5% | −3.5615 → −3.5563 | +0.0052 | 0.0089 | 2 → 2 | 3.05% → 3.12% | 0.008 → 0.003 | +0.0084 → +0.0137 |
| RF-vol + FHS | 5.0% | −3.7562 → −3.7541 | +0.0021 | 0.0089 | 1 → 2 | 5.91% → 5.81% | <0.001 → <0.001 | −0.0015 → +0.0006 |

**P1 SPY, rolling window (1,000 days)**

| Model | α | Mean FZ0, old → new | Change | Luck, largest | Rank | Hit rate | CC p | Gap to FHS-GJR |
|---|---|---|---|---|---|---|---|---|
| Lasso QR (control) | 1.0% | −2.9131 → −2.9427 | **−0.0296** | 0 | 9 → 9 | 2.33% → 2.30% | <0.001 → <0.001 | +0.4553 → +0.4257 |
| Lasso QR (control) | 2.5% | −3.3272 → −3.3554 | **−0.0282** | 0 | 8 → 8 | 3.89% → 3.75% | <0.001 → <0.001 | +0.2622 → +0.2341 |
| Lasso QR (control) | 5.0% | −3.5534 → −3.4555 | **+0.0979** | 0 | 9 → 11 | 7.13% → 6.73% | <0.001 → <0.001 | +0.2158 → +0.3138 |
| Quantile forest | 1.0% | −2.7700 → −2.8012 | **−0.0312** | 0.0096 | 10 → 10 | 1.74% → 1.94% | <0.001 → <0.001 | +0.5984 → +0.5673 |
| Quantile forest | 2.5% | −3.2868 → −3.3074 | **−0.0205** | 0.0096 | 10 → 9 | 3.01% → 3.05% | <0.001 → <0.001 | +0.3027 → +0.2821 |
| Quantile forest | 5.0% | −3.5604 → −3.5831 | **−0.0227** | 0.0096 | 8 → 8 | 5.52% → 5.52% | <0.001 → <0.001 | +0.2088 → +0.1861 |
| Gradient boosting | 1.0% | −2.6841 → −2.7468 | **−0.0628** | 0.0136 | 11 → 11 | 3.21% → 2.80% | <0.001 → <0.001 | +0.6844 → +0.6216 |
| Gradient boosting | 2.5% | −3.2146 → −3.2332 | **−0.0186** | 0.0136 | 11 → 11 | 5.36% → 5.16% | <0.001 → <0.001 | +0.3749 → +0.3563 |
| Gradient boosting | 5.0% | −3.5212 → −3.5247 | −0.0035 | 0.0136 | 11 → 10 | 8.36% → 7.96% | <0.001 → <0.001 | +0.2480 → +0.2445 |
| RF-vol + FHS | 1.0% | −3.1873 → −3.2321 | **−0.0448** | 0.0043 | 5 → 5 | 1.39% → 1.27% | <0.001 → 0.002 | +0.1811 → +0.1363 |
| RF-vol + FHS | 2.5% | −3.4870 → −3.5142 | **−0.0272** | 0.0043 | 5 → 5 | 2.74% → 2.68% | 0.023 → 0.058 | +0.1025 → +0.0753 |
| RF-vol + FHS | 5.0% | −3.6995 → −3.7196 | **−0.0202** | 0.0043 | 5 → 4 | 5.31% → 5.26% | 0.005 → 0.008 | +0.0697 → +0.0496 |

**P2 60/40**

| Model | α | Mean FZ0, old → new | Change | Luck, largest | Rank | Hit rate | CC p | Gap to FHS-GJR |
|---|---|---|---|---|---|---|---|---|
| Lasso QR (control) | 1.0% | −3.5842 → −3.5556 | **+0.0286** | 0 | 7 → 7 | 2.25% → 2.25% | <0.001 → <0.001 | +0.3068 → +0.3353 |
| Lasso QR (control) | 2.5% | −3.9852 → −3.9749 | **+0.0103** | 0 | 6 → 6 | 3.50% → 3.67% | <0.001 → <0.001 | +0.1389 → +0.1492 |
| Lasso QR (control) | 5.0% | −4.2556 → −4.2463 | **+0.0093** | 0 | 6 → 6 | 5.99% → 6.16% | <0.001 → <0.001 | +0.0626 → +0.0719 |
| Quantile forest | 1.0% | −3.3095 → −2.9203 | +0.3892 | 0.3947 | 10 → 11 | 2.20% → 2.32% | <0.001 → <0.001 | +0.5815 → +0.9707 |
| Quantile forest | 2.5% | −3.8319 → −3.6182 | +0.2138 | 0.3947 | 9 → 11 | 3.50% → 3.81% | <0.001 → <0.001 | +0.2922 → +0.5060 |
| Quantile forest | 5.0% | −4.1355 → −4.0297 | +0.1058 | 0.3947 | 8 → 10 | 5.84% → 6.16% | <0.001 → <0.001 | +0.1827 → +0.2885 |
| Gradient boosting | 1.0% | −2.9702 → −3.0161 | **−0.0459** | 0.0237 | 11 → 10 | 3.48% → 3.45% | <0.001 → <0.001 | +0.9207 → +0.8749 |
| Gradient boosting | 2.5% | −3.6831 → −3.6706 | +0.0124 | 0.0237 | 11 → 10 | 5.36% → 5.53% | <0.001 → <0.001 | +0.4411 → +0.4535 |
| Gradient boosting | 5.0% | −4.0611 → −4.0270 | **+0.0340** | 0.0237 | 10 → 11 | 8.31% → 8.43% | <0.001 → <0.001 | +0.2571 → +0.2911 |
| RF-vol + FHS | 1.0% | −3.5846 → −3.5782 | **+0.0064** | 0.0046 | 6 → 6 | 1.91% → 2.00% | <0.001 → <0.001 | +0.3063 → +0.3127 |
| RF-vol + FHS | 2.5% | −3.9615 → −3.9620 | −0.0004 | 0.0046 | 7 → 7 | 3.60% → 3.52% | <0.001 → <0.001 | +0.1626 → +0.1622 |
| RF-vol + FHS | 5.0% | −4.2099 → −4.2111 | −0.0012 | 0.0046 | 7 → 7 | 5.94% → 5.79% | <0.001 → <0.001 | +0.1083 → +0.1070 |

**P3 XIU.TO**

| Model | α | Mean FZ0, old → new | Change | Luck, largest | Rank | Hit rate | CC p | Gap to FHS-GJR |
|---|---|---|---|---|---|---|---|---|
| Lasso QR (control) | 1.0% | −3.5515 → −3.5421 | **+0.0093** | 0 | 6 → 6 | 1.16% → 1.18% | 0.291 → 0.243 | +0.0876 → +0.0969 |
| Lasso QR (control) | 2.5% | −3.7606 → −3.7728 | **−0.0123** | 0 | 4 → 3 | 2.85% → 2.73% | 0.053 → 0.589 | +0.0457 → +0.0335 |
| Lasso QR (control) | 5.0% | −3.9359 → −3.9388 | **−0.0030** | 0 | 4 → 4 | 4.82% → 4.75% | 0.194 → 0.142 | +0.0341 → +0.0311 |
| Quantile forest | 1.0% | −3.3894 → −3.3824 | +0.0070 | 0.0556 | 8 → 8 | 1.41% → 1.55% | 0.007 → 0.002 | +0.2496 → +0.2567 |
| Quantile forest | 2.5% | −3.6564 → −3.6564 | 0.0000 | 0.0556 | 9 → 9 | 2.54% → 2.83% | 0.148 → 0.024 | +0.1499 → +0.1499 |
| Quantile forest | 5.0% | −3.8575 → −3.8705 | −0.0130 | 0.0556 | 9 → 9 | 4.84% → 5.27% | 0.004 → 0.140 | +0.1125 → +0.0994 |
| Gradient boosting | 1.0% | −3.3808 → −3.3785 | +0.0022 | 0.0165 | 9 → 9 | 2.75% → 2.63% | <0.001 → <0.001 | +0.2583 → +0.2605 |
| Gradient boosting | 2.5% | −3.6709 → −3.6748 | −0.0039 | 0.0165 | 8 → 8 | 4.53% → 4.53% | <0.001 → <0.001 | +0.1353 → +0.1315 |
| Gradient boosting | 5.0% | −3.8877 → −3.8818 | +0.0059 | 0.0165 | 8 → 8 | 6.97% → 6.95% | <0.001 → <0.001 | +0.0823 → +0.0881 |
| RF-vol + FHS | 1.0% | −3.5556 → −3.5463 | **+0.0092** | 0.0077 | 5 → 5 | 1.51% → 1.49% | 0.004 → 0.006 | +0.0835 → +0.0927 |
| RF-vol + FHS | 2.5% | −3.7644 → −3.7613 | +0.0032 | 0.0077 | 3 → 4 | 3.14% → 3.08% | 0.002 → 0.003 | +0.0419 → +0.0450 |
| RF-vol + FHS | 5.0% | −3.9428 → −3.9432 | −0.0004 | 0.0077 | 3 → 3 | 5.31% → 5.33% | 0.087 → 0.087 | +0.0272 → +0.0268 |

**Reading [Descriptive].**
1. **The main development findings of v1.0.0 stand.**

   | Finding | v1.0.0 | Re-run | Re-run, other draw of luck |
   |---|---|---|---|
   | Coverage (CC) failures of 12: quantile forest / boosting / hybrid | 11 / 12 / 11 | 11 / 12 / 10 | 11 / 12 / 11 |
   | FHS-GJR's own failures of 12 | 1 | 1 | same model |
   | Smallest ML gap to FHS-GJR on P1 (negative = ML better) | −0.0015 | +0.0006 | −0.0036 |
   | ML worse against FHS-GJR in crises than in calm | 36 of 36 | 36 of 36 | 36 of 36 |
   | Hybrid ahead of FHS-GJR in calm periods | 11 of 12 | 11 of 12 | 11 of 12 |
   | ML ahead of the lasso control | 13 of 36 | 10 of 36 | 10 of 36 |
   | Highest 99% VaR in October 2008: hybrid / FHS-GJR | 3.8% / 14.1% | 3.8% / 14.1% | 3.8% / 14.1% |

2. **The credit spread did not help consistently.** 31 of the 48 changes are larger than luck:
   22 are better without it and 9 worse (all 12 lasso changes count, since it has no luck). On
   SPY 19 of 21 are better, on the 60/40 portfolio 5 of 6 are worse. The two SPY settings share
   the same returns, so they are not independent evidence.
3. **Who ranks first moved in two of 12 cells, both on SPY.** At 99% the lasso control now leads
   FHS-GJR by 0.0058, although its coverage is still rejected. At 95% FHS-GJR leads instead of
   the hybrid, by less than luck. FHS-GJR is first in 11 of 12 cells, as before.
4. **One day makes most of the lasso's gain.** On 1999-01-06 v1.0.0's lasso had VaR and ES at the
   safety floor (0.01%). That day alone makes −0.139 of its −0.162 at 95% on SPY. Without the five
   largest days its changes on SPY are −0.009, −0.003 and +0.010 (95%, 97.5%, 99%), so its first
   place at 99% should not be read as skill.
5. **One seed is not enough for the forests.** The quantile forest's jump on 60/40 (+0.39 at 99%)
   disappears with another seed (−3.315, against −3.310 in v1.0.0), so it says nothing about the
   credit spread. In March 2020 the hybrid's highest 99% VaR is 7.5% here and 11.0% with the
   other seed (v1.0.0: 11.3%). This limits v1.0.0 as well (LIMITATIONS #21).
6. **H4 is still not supported for any model.** Its credit-spread part can no longer be tested.

| Model | Criterion | v1.0.0 | Re-run |
|---|---|---|---|
| RF-vol + FHS | C1: top 3 drivers are volatility/VIX | ✅ vix (vix), gk_5 (volatility), gk_1 (volatility) | ✅ vix (vix), gk_5 (volatility), gk_1 (volatility) |
| RF-vol + FHS | C2: economic signs | ❌ 9/11 positive | ❌ 9/11 positive |
| RF-vol + FHS | C3: stability ≥ 0.6 | ❌ median Spearman 0.544 | ❌ median Spearman 0.593 |
| Quantile forest | C1: top 3 drivers are volatility/VIX | ✅ gk_5 (volatility), vix (vix), pk_1 (volatility) | ❌ vix (vix), gk_5 (volatility), dd_252 (other) |
| Quantile forest | C3: stability ≥ 0.6 | ❌ median Spearman 0.348 | ❌ median Spearman 0.404 |
| Gradient boosting | C1: top 3 drivers are volatility/VIX | ❌ gk_5 (volatility), vix (vix), baa10y_chg_22 (credit) | ❌ gk_5 (volatility), vix (vix), dd_252 (other) |
| Gradient boosting | C2: economic signs | ❌ 8/11 positive | ❌ 9/11 positive |
| Gradient boosting | C3: stability ≥ 0.6 | ✅ median Spearman 0.691 | ✅ median Spearman 0.736 |

   The drawdown feature `dd_252` takes third place for both direct tree models, which costs the
   quantile forest its C1. The term spread stays minor (never above rank 8 of 15).

**Not done.** The lockbox period with the new features: it was opened once, and a second pass would
not be held-out evidence. The later ESR audit files were not rebuilt either. The calibration study
uses no features, so it is unaffected.
