"""Step 2: does anything beat volatility persistence?

Leak-free targets only, corrected protocol only (train-fold quantiles, purge gap).
Compares a no-learning persistence rule, GARCH(1,1), a HAR-style model, and full feature
models (price + order flow + order book where available). Nested comparisons (full vs HAR)
are tested with a paired moving-block bootstrap on pooled out-of-sample predictions.

Usage:
    python -I src/step2.py DATA(.csv|.parquet) --out results/step2/NAME [--block 60]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import build_features, load  # noqa: E402

warnings.filterwarnings("ignore")
W = 20          # volatility window (minutes), label looks at t+1..t+W
Q = 0.95
N_SPLITS = 5
SEED = 42
HAR_WINDOWS = (5, 30, 120, 480)


def load_any(path):
    if str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
        return df
    return load(path)


def features(df):
    r = np.log(df["midpoint"].astype(float)).diff()
    har = pd.DataFrame(index=df.index)
    har["abs_ret"] = r.abs()
    for w in HAR_WINDOWS:
        har[f"rv_{w}"] = np.log(r.rolling(w).std() + 1e-8)
    t = pd.to_datetime(df["system_time"])
    mins = t.dt.hour * 60 + t.dt.minute
    har["tod_sin"] = np.sin(2 * np.pi * mins / 1440)
    har["tod_cos"] = np.cos(2 * np.pi * mins / 1440)
    full = build_features(df).drop(columns=["abs_ret"], errors="ignore")
    if {"high", "low"} <= set(df.columns):
        hl = np.log(df["high"].astype(float) / df["low"].astype(float)) ** 2
        full["parkinson_30"] = np.log(np.sqrt(hl.rolling(30).mean() / (4 * np.log(2))) + 1e-8)
    full = pd.concat([har, full], axis=1)
    lob_cols = [c for c in full.columns if c.startswith(("spread", "bids_", "asks_", "depth"))]
    flow_cols = [c for c in full.columns if c.startswith(("imbalance", "log_volume"))]
    return har, full.replace([np.inf, -np.inf], np.nan), lob_cols, flow_cols, r


def targets(r, n):
    sig_now = r.rolling(W).std()
    sig_fut = sig_now.shift(-W)
    win = int(min(7 * 1440, max(1440, n // 10)))
    adaptive_thr = sig_now.rolling(win, min_periods=win // 2).quantile(Q)  # past data only
    return sig_now, sig_fut, adaptive_thr


def garch_scores(r, fit_idx, score_idx):
    """Fit GARCH(1,1) on training returns; filter the whole series with fixed params;
    score = one-step-ahead conditional vol (ranking equals the W-step forecast for GARCH)."""
    x = (r.fillna(0.0) * 1e4).values
    am = arch_model(x[fit_idx], mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    res = am.fit(disp="off")
    full = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    fx = full.fix(res.params)
    cv = fx.conditional_volatility
    om, al, be = res.params["omega"], res.params["alpha[1]"], res.params["beta[1]"]
    nxt = np.sqrt(om + al * x ** 2 + be * cv ** 2)  # sigma_{t+1|t}
    return nxt[score_idx], res.params.to_dict()


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))


def fit_xgb(X, y):
    """XGBoost with early stopping on the last 20% of the training fold (no test data used).
    No class re-weighting: it only distorts probabilities and does not change ranking metrics much."""
    cut = int(len(y) * 0.8)
    m = XGBClassifier(n_estimators=2000, max_depth=3, learning_rate=0.03, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0, tree_method="hist",
                      eval_metric="aucpr", early_stopping_rounds=100, random_state=SEED, n_jobs=4,
                      verbosity=0)
    m.fit(X[:cut], y[:cut], eval_set=[(X[cut:], y[cut:])], verbose=False)
    return m


def paired_boot(y, a, b, block, n=200, rng=None):
    """Moving-block bootstrap of AP(a) - AP(b). Returns (diff, lo, hi, p_one_sided)."""
    rng = rng or np.random.default_rng(SEED)
    m = len(y)
    nb = int(np.ceil(m / block))
    d0 = average_precision_score(y, a) - average_precision_score(y, b)
    ds = []
    for _ in range(n):
        s = rng.integers(0, m - block, nb)
        ix = (s[:, None] + np.arange(block)).ravel()[:m]
        if y[ix].sum() == 0:
            continue
        ds.append(average_precision_score(y[ix], a[ix]) - average_precision_score(y[ix], b[ix]))
    ds = np.array(ds)
    return float(d0), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float((ds <= 0).mean())


def run(path, out, block, nboot=200):
    df = load_any(path)
    har, full, lob_cols, flow_cols, r = features(df)
    sig_now, sig_fut, adaptive_thr = targets(r, len(df))
    nolob_cols = [c for c in full.columns if c not in lob_cols]
    sets = {"har": list(har.columns), "full_no_lob": nolob_cols, "full": list(full.columns)}
    if not lob_cols:
        sets.pop("full")  # no order-book data: full_no_lob is the full set
    valid = full.notna().all(axis=1) & sig_fut.notna() & adaptive_thr.notna()
    rows = np.where(valid.values)[0]
    gap = W + 1
    tss = TimeSeriesSplit(n_splits=N_SPLITS)
    recs, preds, garch_params = [], [], []

    for tname in ("future_vol", "future_vol_adaptive"):
        for fold, (tr, te) in enumerate(tss.split(rows)):
            tr_i, te_i = rows[tr][:-gap], rows[te]
            if tname == "future_vol":
                thr = sig_fut.iloc[tr_i].quantile(Q)
                y = (sig_fut > thr).astype(int).values
            else:
                y = (sig_fut > adaptive_thr).astype(int).values
            ytr, yte = y[tr_i], y[te_i]
            scores = {"naive_current_vol": sig_now.values[te_i]}
            g, gp = garch_scores(r, tr_i, te_i)
            scores["garch11"] = g
            garch_params.append(dict(target=tname, fold=fold, **gp))
            for sname, cols in sets.items():
                Xtr, Xte = full[cols].values[tr_i], full[cols].values[te_i]
                m = logit().fit(Xtr, ytr)
                scores[f"logit_{sname}"] = m.predict_proba(Xte)[:, 1]
                m = fit_xgb(Xtr, ytr)
                scores[f"xgb_{sname}"] = m.predict_proba(Xte)[:, 1]
            prev = yte.mean()
            for k, p in scores.items():
                ap = average_precision_score(yte, p)
                recs.append(dict(target=tname, fold=fold, model=k, prevalence=prev, pr_auc=ap,
                                 lift=ap / prev, roc_auc=roc_auc_score(yte, p),
                                 test_start=str(df["system_time"].iloc[te_i[0]])))
            preds.append(pd.DataFrame(dict(target=tname, fold=fold, idx=te_i, y=yte, **scores)))
            print(f"  {tname} fold {fold} done", flush=True)

    R = pd.DataFrame(recs)
    P = pd.concat(preds)
    summ = R.groupby(["target", "model"])[["prevalence", "pr_auc", "lift", "roc_auc"]].mean()
    # paired tests vs the persistence rule and nested (full vs HAR)
    tests = []
    for tname, g in P.groupby("target"):
        y = g["y"].values
        models = [c for c in g.columns if c not in ("target", "fold", "idx", "y")]
        # rank-normalise within fold so pooled AP compares like with like across folds
        G = g.copy()
        for c in models:
            G[c] = G.groupby("fold")[c].rank(pct=True)
        pairs = [(m, "naive_current_vol") for m in models if m != "naive_current_vol"]
        pairs += [(f"logit_{s}", "logit_har") for s in sets if s != "har"]
        pairs += [(f"xgb_{s}", "xgb_har") for s in sets if s != "har"]
        if "full" in sets:
            pairs += [("logit_full", "logit_full_no_lob"), ("xgb_full", "xgb_full_no_lob")]
        for a, b in pairs:
            d, lo, hi, p = paired_boot(y, G[a].values, G[b].values, block, n=nboot)
            tests.append(dict(target=tname, model=a, vs=b, delta_pooled_pr_auc=d, ci_lo=lo, ci_hi=hi, p_value=p))
    T = pd.DataFrame(tests)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "folds.csv", index=False)
    summ.round(4).to_csv(out / "summary.csv")
    T.round(4).to_csv(out / "paired_tests.csv", index=False)
    pd.DataFrame(garch_params).to_csv(out / "garch_params.csv", index=False)
    (out / "meta.json").write_text(json.dumps(dict(rows=len(df), start=str(df.system_time.iloc[0]),
                                                   end=str(df.system_time.iloc[-1]), lob_cols=lob_cols,
                                                   flow_cols=flow_cols, block=block), indent=2))
    pd.set_option("display.width", 220)
    print(summ.round(3))
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=60)
    ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args()
    run(a.data, a.out, a.block, a.nboot)
