"""Rebuilt pipeline for 'Volatility-Aware Extreme Event Detection in HF Financial Markets'.

Reproduces the original (leaky) experiment and runs corrected, leak-free variants.

Usage:
    python -I src/pipeline.py data/BTC_1min.csv --out results/BTC_1min
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

H = 3            # forecast horizon (minutes), as in the paper
W_LABEL = 20     # rolling-vol window used in the label (paper's EDA window)
Q_RET = 0.98     # paper says 0.995 but reports ~2% positives; 0.98 matches the 2%
Q_VOL = 0.95
N_SPLITS = 5
ALPHA = 0.15     # min precision for threshold calibration
T_MIN = 0.01
SEED = 42


# --------------------------------------------------------------------------- data
def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    tcol = next((c for c in df.columns if "time" in c.lower()), None)
    if tcol:
        df[tcol] = pd.to_datetime(df[tcol])
        df = df.sort_values(tcol).set_index(tcol)
    return df.reset_index(drop=False)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features use information up to and including t only (paper Sec. IV-D)."""
    p = df["midpoint"].astype(float)
    r = np.log(p).diff()
    F = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 5, 10):
        F[f"ret_lag{k}"] = r.shift(k - 1)
    F["abs_ret"] = r.abs()
    F["ret_diff"] = r.diff()
    for w in (5, 10, 30, 100):
        F[f"vol_{w}"] = r.rolling(w).std()
    F["vol_ratio_5_100"] = F["vol_5"] / F["vol_100"]
    for w in (3, 5, 7, 10, 30):
        F[f"mom_{w}"] = r.rolling(w).sum()
    F["sign_lag1"] = np.sign(r)
    F["pos_ratio_10"] = (r > 0).rolling(10).mean()
    if {"buys", "sells"} <= set(df.columns):
        b, s = df["buys"].astype(float), df["sells"].astype(float)
        F["imbalance"] = (b - s) / (b + s).replace(0, np.nan)
        F["imbalance_diff"] = F["imbalance"].diff()
        F["log_volume"] = np.log1p(b + s)
    if "spread" in df.columns:
        sp = df["spread"].astype(float)
        F["spread"] = sp
        F["spread_diff"] = sp.diff()
        F["spread_vol_10"] = sp.rolling(10).std()
    # top-of-book depth features (first 5 levels), if present
    for side in ("bids", "asks"):
        cols = [f"{side}_notional_{i}" for i in range(5) if f"{side}_notional_{i}" in df.columns]
        if cols:
            F[f"{side}_depth5"] = np.log1p(df[cols].astype(float).sum(axis=1))
    if "bids_depth5" in F and "asks_depth5" in F:
        F["depth_imb"] = F["bids_depth5"] - F["asks_depth5"]
    return F.replace([np.inf, -np.inf], np.nan)


@dataclass
class Series:
    r: pd.Series            # log return r_t
    R_fut: pd.Series        # sum r_{t+1..t+H}
    sig_now: pd.Series      # Std(r_{t-w+1..t})  -- backward looking (paper Eq. 5)
    sig_fut: pd.Series      # Std(r_{t+1..t+W})  -- forward looking (corrected)


def make_series(df: pd.DataFrame) -> Series:
    r = np.log(df["midpoint"].astype(float)).diff()
    R_fut = sum(r.shift(-i) for i in range(1, H + 1))
    sig_now = r.rolling(W_LABEL).std()
    sig_fut = r.rolling(W_LABEL).std().shift(-W_LABEL)
    return Series(r, R_fut, sig_now, sig_fut)


# --------------------------------------------------------------------------- targets
# Each target is a function (S, train_idx) -> labels for all rows. Quantiles are taken
# either on the full sample (as the paper does) or on the training fold only.
def tgt_baseline(S, idx):
    tau = S.R_fut.abs().iloc[idx].quantile(Q_RET)
    return (S.R_fut.abs() > tau).astype(float).where(S.R_fut.notna())


def tgt_paper_vol(S, idx):
    tau = S.R_fut.abs().iloc[idx].quantile(Q_RET)
    thr = S.sig_now.iloc[idx].quantile(Q_VOL)
    y = (S.R_fut.abs() > tau) | (S.sig_now > thr)
    return y.astype(float).where(S.R_fut.notna() & S.sig_now.notna())


def tgt_future_vol(S, idx):
    """Corrected: high volatility over the *next* W minutes (purely future)."""
    thr = S.sig_fut.iloc[idx].quantile(Q_VOL)
    return (S.sig_fut > thr).astype(float).where(S.sig_fut.notna())


def tgt_future_either(S, idx):
    """Corrected analogue of the paper's target: large future return OR high future vol."""
    tau = S.R_fut.abs().iloc[idx].quantile(Q_RET)
    thr = S.sig_fut.iloc[idx].quantile(Q_VOL)
    y = (S.R_fut.abs() > tau) | (S.sig_fut > thr)
    return y.astype(float).where(S.R_fut.notna() & S.sig_fut.notna())


TARGETS = {
    "baseline_return": tgt_baseline,
    "paper_volaware_LEAKY": tgt_paper_vol,
    "future_vol": tgt_future_vol,
    "future_return_or_vol": tgt_future_either,
}


# --------------------------------------------------------------------------- models
def xgb(pos_w):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="aucpr",
                         random_state=SEED, n_jobs=4, verbosity=0)


def models(pos_w):
    return {
        "logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced_subsample",
                                     n_jobs=4, random_state=SEED),
        "xgb": xgb(pos_w),
    }


VOL_FEATS_PREFIX = ("vol_", "abs_ret", "spread_vol")


def calibrate_threshold(y, p):
    """max recall s.t. precision >= ALPHA, threshold >= T_MIN (paper Eq. 12-13)."""
    best_t, best_rec = 0.5, -1
    for t in np.unique(np.quantile(p, np.linspace(0, 1, 201))):
        if t < T_MIN:
            continue
        pred = p >= t
        if pred.sum() == 0:
            continue
        prec = y[pred].mean()
        rec = pred[y == 1].mean() if y.sum() else 0
        if prec >= ALPHA and rec > best_rec:
            best_t, best_rec = t, rec
    return best_t


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    return dict(pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), prevalence=float(y.mean()))


def block_bootstrap_ci(y, p, n=300, block=60, rng=None):
    rng = rng or np.random.default_rng(SEED)
    m = len(y)
    nb = int(np.ceil(m / block))
    vals = []
    for _ in range(n):
        starts = rng.integers(0, m - block, nb)
        ix = np.concatenate([np.arange(s, s + block) for s in starts])[:m]
        if y[ix].sum() == 0:
            continue
        vals.append(average_precision_score(y[ix], p[ix]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------------- experiment
def run(df: pd.DataFrame, out: Path, leaky_protocol: bool):
    """leaky_protocol=True replicates the paper: full-sample quantiles and threshold tuned on the
    test fold. False: quantiles from the training fold, threshold tuned on the last 20% of the
    training fold, and an H+W_LABEL-row purge gap between train and test."""
    F = build_features(df)
    S = make_series(df)
    feat_cols = list(F.columns)
    novol_cols = [c for c in feat_cols if not c.startswith(VOL_FEATS_PREFIX)]
    valid = F.notna().all(axis=1).values
    rows = np.where(valid)[0]
    tss = TimeSeriesSplit(n_splits=N_SPLITS)
    gap = H + W_LABEL
    records, preds = [], []

    for tname, tfun in TARGETS.items():
        for fold, (tr, te) in enumerate(tss.split(rows)):
            tr_i, te_i = rows[tr], rows[te]
            if not leaky_protocol:
                tr_i = tr_i[: len(tr_i) - gap]  # purge rows whose labels overlap the test period
            q_idx = np.arange(len(df)) if leaky_protocol else tr_i
            y_all = tfun(S, q_idx)
            tr_i = tr_i[y_all.iloc[tr_i].notna().values]
            te_i = te_i[y_all.iloc[te_i].notna().values]
            ytr, yte = y_all.iloc[tr_i].values.astype(int), y_all.iloc[te_i].values.astype(int)
            if ytr.sum() < 5 or yte.sum() < 2:
                continue
            pos_w = (ytr == 0).sum() / max(ytr.sum(), 1)

            # Calibration split inside training for the corrected protocol
            cut = int(len(tr_i) * 0.8)
            fit_i, cal_i = (tr_i, te_i) if leaky_protocol else (tr_i[:cut], tr_i[cut:])

            scores = {}
            # Naive rule: score = current rolling vol (no learning at all)
            scores["naive_current_vol"] = (S.sig_now.iloc[te_i].values, S.sig_now.iloc[cal_i].values)
            for mname, mdl in models(pos_w).items():
                for fs_name, cols in (("all", feat_cols), ("no_vol", novol_cols)):
                    if mname != "xgb" and fs_name == "no_vol":
                        continue
                    yfit = y_all.iloc[fit_i].values.astype(int)
                    if yfit.sum() < 3:
                        continue
                    mdl.fit(F.iloc[fit_i][cols].values, yfit)
                    p_te = mdl.predict_proba(F.iloc[te_i][cols].values)[:, 1]
                    p_cal = mdl.predict_proba(F.iloc[cal_i][cols].values)[:, 1]
                    scores[f"{mname}_{fs_name}"] = (p_te, p_cal)

            print(f"  [{'paper' if leaky_protocol else 'corrected'}] {tname} fold {fold} done", flush=True)
            ycal = y_all.iloc[cal_i].values.astype(int)
            for sname, (p_te, p_cal) in scores.items():
                if sname.startswith("naive"):
                    # map vol to [0,1] rank so the threshold rule is comparable
                    ref = np.sort(p_cal)
                    p_te = np.searchsorted(ref, p_te) / len(ref)
                    p_cal = np.searchsorted(ref, p_cal) / len(ref)
                t = calibrate_threshold(ycal, p_cal) if ycal.sum() else 0.5
                rec = dict(target=tname, fold=fold, model=sname, **metrics(yte, p_te, t))
                records.append(rec)
                preds.append(pd.DataFrame(dict(target=tname, fold=fold, model=sname, idx=te_i, y=yte, p=p_te)))

    res = pd.DataFrame(records)
    P = pd.concat(preds)
    summ = res.groupby(["target", "model"]).mean(numeric_only=True).drop(columns="fold")
    cis, pooled = {}, {}
    for (tname, mname), g in P.groupby(["target", "model"]):
        cis[(tname, mname)] = block_bootstrap_ci(g.y.values, g.p.values)
        pooled[(tname, mname)] = average_precision_score(g.y.values, g.p.values)
    # CIs are for the pooled (all test folds concatenated) PR-AUC, not the fold mean
    summ["pr_auc_pooled"] = [pooled[k] for k in summ.index]
    summ["pr_auc_ci_lo"] = [cis[k][0] for k in summ.index]
    summ["pr_auc_ci_hi"] = [cis[k][1] for k in summ.index]
    out.mkdir(parents=True, exist_ok=True)
    tag = "paper_protocol" if leaky_protocol else "corrected_protocol"
    res.to_csv(out / f"folds_{tag}.csv", index=False)
    summ.round(4).to_csv(out / f"summary_{tag}.csv")
    P.to_parquet(out / f"preds_{tag}.parquet") if _has_parquet() else None
    return summ


def leak_diagnostics(df: pd.DataFrame) -> dict:
    """How much of the paper's volatility-aware label is already known at time t?"""
    S = make_series(df)
    F = build_features(df)
    idx = np.arange(len(df))
    y = tgt_paper_vol(S, idx)
    yb = tgt_baseline(S, idx)
    known_now = (S.sig_now > S.sig_now.quantile(Q_VOL))
    m = y.notna()
    pos = y[m] == 1
    corr = np.corrcoef(S.sig_now[m & F["vol_30"].notna()], F["vol_30"][m & F["vol_30"].notna()])[0, 1]
    return dict(
        n=int(m.sum()),
        baseline_prevalence=float(yb[yb.notna()].mean()),
        paper_target_prevalence=float(y[m].mean()),
        share_of_paper_positives_determined_at_t=float(known_now[m][pos].mean()),
        share_of_paper_positives_from_future_return_only=float(((yb[m] == 1) & ~known_now[m])[pos].mean()),
        corr_label_sigma_vs_feature_vol30=float(corr),
    )


def _has_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = load(a.csv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    diag = leak_diagnostics(df)
    (out / "leak_diagnostics.json").write_text(json.dumps(diag, indent=2))
    print("LEAK DIAGNOSTICS", json.dumps(diag, indent=2))
    pd.set_option("display.width", 200)
    for leaky in (True, False):
        s = run(df, out, leaky)
        print("\n=== ", "PAPER PROTOCOL" if leaky else "CORRECTED PROTOCOL")
        print(s[["prevalence", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi", "roc_auc", "precision", "recall", "f1"]].round(3))


if __name__ == "__main__":
    main()
