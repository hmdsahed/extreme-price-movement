# Volatility-aware extreme event detection — corrected study

Rebuilt code for the paper *Volatility-Aware Extreme Event Detection in High-Frequency Financial Markets*.

## The flaw being fixed
The original volatility-aware target labels row t positive if `|R_{t+1..t+H}| > τ` **or** `σ_t > σ_thr`, where
`σ_t = Std(r_{t-w+1..t})` is backward-looking and is also (in near-identical form) a model feature.
Most positives are therefore known at prediction time, so the PR-AUC jump (0.06 → 0.40) is label leakage.
Secondary leaks: τ and σ_thr taken from the full sample, and the decision threshold tuned on the test fold.

## What `src/pipeline.py` does
* `paper_protocol`: replicates the original setup (full-sample quantiles, threshold tuned on the test fold).
* `corrected_protocol`: train-fold quantiles, threshold tuned on the last 20% of training, purge gap of H+w rows.
* Targets: `baseline_return`, `paper_volaware_LEAKY`, `future_vol` (Std over t+1..t+w), `future_return_or_vol`.
* Models: naive current-volatility rule (no learning), logistic regression, random forest, XGBoost (with and without volatility features).
* Block-bootstrap 95% CIs on PR-AUC; leak diagnostics in `leak_diagnostics.json`.

## Data
Kaggle: `martinsn/high-frequency-crypto-limit-order-book-data` (BTC/ETH/ADA, 1 min, 7–19 Apr 2021). Place CSVs in `data/`.

```
pip install -r requirements.txt
python -I src/pipeline.py data/BTC_1min.csv --out results/BTC_1min
```

## Step 2 and paper
```
python -I src/prepare_binance.py RAW_ZIP_DIR data/binance        # Binance 1-min klines → parquet
python -I src/step2.py data/BTC_1min.csv --out results/step2/LOB_BTC
python -I src/step2.py data/binance/BTCUSDT_1m.parquet --out results/step2/BINANCE_BTCUSDT --block 1440 --nboot 100
python -I src/figures.py data paper/figures
cd paper && latexmk -pdf main.tex
```
Findings: `results/STEP1_FINDINGS.md`, `results/STEP2_FINDINGS.md`. Manuscript: `paper/main.tex` (PDF: `paper/main.pdf`), notes in `paper/REVISION_NOTES.md`.
