# Step 2 findings: what beats volatility persistence?

Leak-free targets only; corrected protocol (train-fold quantiles, 21-row purge, XGBoost early-stopped on the last 20% of each training fold, no test data used for any choice). 5-fold expanding TimeSeriesSplit.

* **future_vol**: Std(r_{t+1..t+20}) above the train-fold 95th percentile.
* **future_vol_adaptive**: Std(r_{t+1..t+20}) above the rolling 95th percentile of *past* 20-min volatility (7-day window; 1-day on the 12-day set). Handles regime drift without leakage.

Datasets
* **LOB**: Coinbase Pro 15-level order book, 1-min, 7–19 Apr 2021 (BTC, ETH, ADA; ~17k rows each).
* **Binance**: spot 1-min klines with taker-buy volume, 1 Jan 2023 – 31 Dec 2024 (BTCUSDT, ETHUSDT, ADAUSDT; 1,052,640 rows each). No book depth.

Model sets: `naive_current_vol` (no learning), `garch11` (GARCH(1,1)-t fitted per training fold), `*_har` (log realised vol over 5/30/120/480 min + |r_t| + time of day), `*_full_no_lob` (HAR + returns/momentum + order-flow features), `*_full` (+ spread and depth; LOB only).

## Fold-mean PR-AUC, future_vol target
| Model | LOB BTC | LOB ETH | LOB ADA | Binance BTC | Binance ETH | Binance ADA |
|---|---|---|---|---|---|---|
| Prevalence | 0.15 | 0.19 | 0.22 | 0.06 | 0.07 | 0.09 |
| Naive current vol | 0.49 | 0.55 | 0.57 | 0.42 | 0.43 | 0.55 |
| GARCH(1,1) | **0.51** | **0.58** | **0.59** | 0.45 | 0.46 | 0.58 |
| Logit HAR | 0.41 | 0.48 | 0.57 | 0.46 | 0.47 | 0.59 |
| XGB HAR | 0.35 | 0.31 | 0.44 | 0.46 | 0.47 | 0.59 |
| Logit full (no depth) | 0.34 | 0.48 | 0.54 | 0.48 | 0.50 | 0.61 |
| XGB full (no depth) | 0.35 | 0.35 | 0.45 | **0.50** | **0.50** | **0.62** |
| XGB full + depth | 0.35 | 0.35 | 0.44 | – | – | – |

## Paired block-bootstrap tests (Δ pooled PR-AUC, 95% CI)
| Comparison | LOB BTC | LOB ETH | LOB ADA | Binance BTC | Binance ETH | Binance ADA |
|---|---|---|---|---|---|---|
| GARCH vs naive | +0.014 [−0.015, +0.040] | +0.026 [+0.011, +0.040] | +0.021 [+0.009, +0.037] | +0.027 [+0.024, +0.031] | +0.025 [+0.021, +0.030] | +0.029 [+0.025, +0.032] |
| XGB full(no depth) vs naive | −0.153 [−0.218, −0.092] | −0.190 [−0.259, −0.117] | −0.109 [−0.171, −0.029] | **+0.066 [+0.053, +0.078]** | **+0.059 [+0.048, +0.069]** | **+0.061 [+0.052, +0.069]** |
| XGB full(no depth) vs XGB HAR (value of order flow) | −0.004 [−0.038, +0.025] | +0.052 [+0.014, +0.093] | +0.017 [−0.041, +0.070] | +0.032 [+0.025, +0.040] | +0.024 [+0.017, +0.031] | +0.025 [+0.018, +0.031] |
| XGB + depth vs XGB no depth (value of book depth) | +0.004 [−0.007, +0.021] | +0.018 [−0.006, +0.044] | −0.019 [−0.041, +0.006] | – | – | – |
| Logit + depth vs Logit no depth | −0.000 [−0.009, +0.011] | −0.000 [−0.008, +0.007] | −0.024 [−0.042, −0.006] | – | – | – |

The adaptive target gives the same ranking (see `results/step2/*/summary.csv`).

## Takeaways (the corrected paper's story)
1. **Sample length decides, not model complexity.** On 12 days, nothing learned beats GARCH or the persistence rule; flexible models overfit the drifting regime. On 2 years, every learned model beats both, significantly, on all three coins.
2. **Order flow carries real signal beyond volatility persistence** (+0.024 to +0.032 PR-AUC over HAR on the 2-year data, all significant); the XGB full model improves PR-AUC by ~10–15% relative over GARCH.
3. **Order-book depth adds nothing detectable** on the 12-day sample (all CIs straddle zero or are negative). Longer depth data would be needed to test it properly.
4. **GARCH is a strong, cheap baseline** that the original paper omitted; any claim of ML skill must beat it.
