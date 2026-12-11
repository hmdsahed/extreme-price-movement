# Revision notes (v2 → v3)

**Target journal: Applied Intelligence (Springer).** Submission file: `paper/springer/main.tex` (Springer Nature `sn-jnl` template, `sn-basic`, numbered references, line numbers; PDF `paper/springer/main.pdf`). Abstract 228 words (limit 150–250), 6 keywords (limit 4–6), Statements and Declarations section included. `paper/main.tex` is the earlier single-column generic version.

`main.tex` is the rewritten manuscript; `original_v2.tex` is the version that was on arXiv (2607.17555v2), kept for reference.

## Substantive changes
* **Core result replaced.** The volatility-aware target's PR-AUC gain is shown to be label leakage: the volatility-aware target used trailing σ_t (also a model feature), full-sample quantiles, and a threshold tuned on the test fold. New Section IV quantifies it (81–85% of positives known at t; a no-learning rule scores 0.80–0.83).
* **New leak-free target**: high realised volatility over the next 20 min, fixed (train-fold) and regime-adaptive (past-only) thresholds.
* **New protocol**: purged expanding-window CV, all thresholds/scalers/early stopping from training data only.
* **New baselines**: persistence, GARCH(1,1)-t, HAR-type logistic/XGBoost; paired moving-block bootstrap tests.
* **New data**: ETH and ADA LOB (same 12 days), plus 2 years of Binance 1-min data for BTC/ETH/ADA.
* **New conclusion**: sample length decides whether ML beats GARCH; order flow adds significant information on the long sample; book depth adds nothing detectable on the 12-day sample.
* The paper does not refer to the earlier version; the leaky formulation is presented as a common approach that the paper evaluates.

## Fixes to the old manuscript
* Stray ``` before the Literature Review removed.
* Inconsistent baseline PR-AUC (0.06 in abstract vs 0.08 in results) gone; random baseline and model results are now reported separately.
* Eq. (3) said the 0.995 quantile but 2% positives were reported; now the 0.98 quantile, with a note.
* Malformed citations fixed: `\cite{11}` (ARIMA/GARCH benchmarks → Bollerslev 1986 + b12), `[12]` (GARCH-ANN → b17), `[6]` (temporal splits; paragraph rewritten, Tashman b7 cited).
* b13 (Murray et al.) now cited for ensembles not beating the best single model (previously misattributed to b15).
* b11 now cited in the introduction.
* Claims about "multiple temporal resolutions", SMOTE-style pipelines and threshold calibration that had no supporting experiment were removed.
* 11 new references (GARCH, HAR, realised volatility, stylized facts, leakage, purging, block bootstrap, PR curves, XGBoost, data recorder).
* Reformatted for Intelligent Systems in Accounting, Finance and Management (Wiley): single-column, 12 pt, 1.5 spacing, line numbers, title page, Data Availability, Conflict of Interest, Funding and Author Contributions sections (the last three need the authors to fill in; marked in red).

## Please check
* The new title and abstract.
* Section II.A–E is your original literature review with only the citation fixes; it is long relative to the rest and could be trimmed for a journal.

## Added for the journal version
* Fig. 5: precision–recall curves (last fold, LOB vs Binance, BTC).
* Fig. 6 and Section 6.3: performance vs training length on a fixed test period (Sep–Dec 2024). Learned models overtake GARCH after 3 months (BTC), 6 months (ETH), 6–12 months (ADA); at 12 days XGBoost is below GARCH on all three, even on Binance, which shows the short-sample failure is about length, not the market.
* Fig. 7: weekly event rate under fixed vs regime-adaptive thresholds (BTC 2023–2024).
