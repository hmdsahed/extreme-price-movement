# Step 1 findings: leakage confirmed (BTC, ETH, ADA — 1-min Coinbase LOB, 7–19 Apr 2021)

Data provenance: Coinbase Pro websocket, 15 book levels, recorded with the crypto-rl toolkit (Sadighian); Kaggle `martinsn/high-frequency-crypto-limit-order-book-data`. BTC_1min has 17,113 rows, matching the paper.

## 1. The label is mostly known at prediction time
| | BTC | ETH | ADA |
|---|---|---|---|
| Paper-target prevalence (paper reports ~6.1%) | 6.1% | 6.2% | 5.9% |
| Share of positives already determined at time t (σ_t > σ_thr) | 82% | 81% | 85% |
| Share of positives that are genuinely future (large return only) | 18% | 19% | 15% |
| corr(label σ_t, feature vol_30) | 0.97 | 0.97 | 0.97 |

## 2. A rule with no learning beats the paper's model on the paper's target
Fold-mean PR-AUC, paper protocol (full-sample quantiles, threshold on test fold), 5-fold TimeSeriesSplit:

| Model | BTC | ETH | ADA |
|---|---|---|---|
| Rank by current rolling volatility (no ML) | **0.80** | **0.82** | **0.83** |
| XGBoost, all features (paper's setup; paper reports ~0.40) | 0.53 | 0.55 | 0.64 |
| XGBoost, volatility features removed | 0.42 | 0.33 | 0.42 |
| Baseline return target, XGBoost (paper reports ~0.08) | 0.07 | 0.05 | 0.11 |

## 3. Leak-free target (high volatility over the *next* 20 min), corrected protocol
Train-fold quantiles, threshold tuned on last 20% of training, purge gap of 23 rows.

| Model | BTC | ETH | ADA |
|---|---|---|---|
| Prevalence (random PR-AUC) | 0.13 | 0.13 | 0.21 |
| Naive: current volatility | **0.41** | 0.40 | 0.45 |
| Logistic regression | 0.37 | **0.41** | 0.45 |
| Random forest | 0.36 | 0.38 | **0.46** |
| XGBoost | 0.26 | 0.30 | 0.41 |

Takeaways
* The 0.06 → 0.40 "improvement" is label leakage, not detection skill.
* Future volatility *is* predictable (~3× random), but almost all of that comes from volatility persistence; ML models do not beat the persistence rule on this data. XGBoost is the weakest model.
* Train-fold thresholds give ~2× the expected prevalence in test folds: the 12-day sample drifts from calm to volatile (non-stationarity), which the paper's full-sample quantiles hide.
* Minor: Eq. (3) uses the 0.995 quantile, which gives 0.5% positives, not the 2% reported; the 0.98 quantile reproduces 2%.
