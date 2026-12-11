"""Performance vs training-sample length on Binance data (adaptive, leak-free target).

Fixed test period: the last 4 months of the sample. Training windows of increasing length end
W+1 minutes before the test period (purge). Usage:
    python -I src/learning_curve.py data/binance/BTCUSDT_1m.parquet --out results/learning_curve/BTCUSDT
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
from step2 import W, features, fit_xgb, garch_scores, load_any, logit, targets  # noqa: E402

DAY = 1440
LENGTHS = {"12 days": 12, "1 month": 30, "3 months": 91, "6 months": 182, "12 months": 365, "20 months": 608}


def main(path, out):
    df = load_any(path)
    har, full, lob, flow, r = features(df)
    sig_now, sig_fut, adp = targets(r, len(df))
    y = (sig_fut > adp).astype(float).where(sig_fut.notna() & adp.notna())
    valid = (full.notna().all(axis=1) & y.notna()).values
    test_start = len(df) - 122 * DAY
    te = np.arange(test_start, len(df))
    te = te[valid[te]]
    yte = y.values[te].astype(int)
    cols_har, cols_full = list(har.columns), list(full.columns)
    recs = []
    for name, days in LENGTHS.items():
        end = test_start - (W + 1)
        tr = np.arange(max(0, end - days * DAY), end)
        tr = tr[valid[tr]]
        ytr = y.values[tr].astype(int)
        sc = {"Persistence": sig_now.values[te]}
        sc["GARCH(1,1)"], _ = garch_scores(r, tr, te)
        sc["Logistic HAR"] = logit().fit(full[cols_har].values[tr], ytr).predict_proba(full[cols_har].values[te])[:, 1]
        sc["Logistic full"] = logit().fit(full[cols_full].values[tr], ytr).predict_proba(full[cols_full].values[te])[:, 1]
        sc["XGBoost full"] = fit_xgb(full[cols_full].values[tr], ytr).predict_proba(full[cols_full].values[te])[:, 1]
        for k, p in sc.items():
            recs.append(dict(train=name, days=days, model=k, pr_auc=average_precision_score(yte, p),
                             prevalence=yte.mean()))
        print(name, "done", flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(recs)
    R.to_csv(out / "learning_curve.csv", index=False)
    print(R.pivot(index="days", columns="model", values="pr_auc").round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.data, a.out)
