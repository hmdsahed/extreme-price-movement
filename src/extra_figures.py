"""Extra figures: event-rate drift, precision-recall curves, learning curves.
Usage: python -I src/extra_figures.py LOB_DIR BINANCE_PARQUET_DIR OUT_DIR"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit

sys.path.insert(0, str(Path(__file__).parent))
from figures import COINS, S, TXT2, plt  # noqa: E402
from step2 import N_SPLITS, Q, W, features, fit_xgb, garch_scores, load_any, logit, targets  # noqa: E402

R = Path("results")


def fig_drift(bn, out):
    """Daily event rate under a fixed threshold (estimated on the first fold's training data)
    vs the regime-adaptive threshold, BTCUSDT 2023-2024."""
    df = load_any(Path(bn) / "BTCUSDT_1m.parquet")
    r = np.log(df["midpoint"]).diff()
    sig_now, sig_fut, adp = targets(r, len(df))
    first_train = len(df) // (N_SPLITS + 1)
    thr = sig_fut.iloc[:first_train].quantile(Q)
    t = pd.to_datetime(df["system_time"])
    fixed = (sig_fut > thr).where(sig_fut.notna()).groupby(t.dt.floor("7D")).mean() * 100
    adapt = (sig_fut > adp).where(sig_fut.notna() & adp.notna()).groupby(t.dt.floor("7D")).mean() * 100
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.plot(fixed.index, fixed.values, color=S[1], lw=1.2, label="Fixed threshold (first training fold)")
    ax.plot(adapt.index, adapt.values, color=S[0], lw=1.2, label="Regime-adaptive threshold")
    ax.axhline(5, color=TXT2, lw=0.8, ls="--")
    ax.set_ylabel("Weekly event rate (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), fontsize=7)
    fig.savefig(out / "fig_event_rate_drift.pdf")
    plt.close(fig)


def last_fold_scores(df):
    har, full, lob, flow, r = features(df)
    sig_now, sig_fut, adp = targets(r, len(df))
    nolob = [c for c in full.columns if c not in lob]
    valid = full.notna().all(axis=1) & sig_fut.notna() & adp.notna()
    rows = np.where(valid.values)[0]
    tr, te = list(TimeSeriesSplit(n_splits=N_SPLITS).split(rows))[-1]
    tr_i, te_i = rows[tr][: -(W + 1)], rows[te]
    thr = sig_fut.iloc[tr_i].quantile(Q)
    y = (sig_fut > thr).astype(int).values
    sc = {"Persistence": sig_now.values[te_i]}
    sc["GARCH(1,1)"], _ = garch_scores(r, tr_i, te_i)
    sc["Logistic full"] = logit().fit(full[nolob].values[tr_i], y[tr_i]).predict_proba(full[nolob].values[te_i])[:, 1]
    sc["XGBoost full"] = fit_xgb(full[nolob].values[tr_i], y[tr_i]).predict_proba(full[nolob].values[te_i])[:, 1]
    return y[te_i], sc


def fig_pr(lob, bn, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
    for k, (title, df) in enumerate([("12-day Coinbase LOB, BTC (last fold)", load_any(Path(lob) / "BTC_1min.csv")),
                                     ("2-year Binance, BTC (last fold)", load_any(Path(bn) / "BTCUSDT_1m.parquet"))]):
        y, sc = last_fold_scores(df)
        for i, (name, p) in enumerate(sc.items()):
            pr, rc, _ = precision_recall_curve(y, p)
            ax[k].plot(rc, pr, color=S[i], lw=1.2, label=name)
        ax[k].axhline(y.mean(), color=TXT2, lw=0.8, ls="--")
        ax[k].text(0.98, y.mean() + 0.02, "random", ha="right", fontsize=7, color=TXT2)
        ax[k].set_title(title, fontsize=8)
        ax[k].set_xlabel("Recall")
        ax[k].set_xlim(0, 1)
        ax[k].set_ylim(0, 1)
    ax[0].set_ylabel("Precision")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.savefig(out / "fig_pr_curves.pdf")
    plt.close(fig)


def fig_learning(out):
    models = ["Persistence", "GARCH(1,1)", "Logistic HAR", "Logistic full", "XGBoost full"]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.4), sharey=False)
    for k, c in enumerate(COINS):
        d = pd.read_csv(R / "learning_curve" / f"{c}USDT" / "learning_curve.csv")
        for i, m in enumerate(models):
            g = d[d.model == m].sort_values("days")
            ax[k].plot(np.arange(len(g)), g.pr_auc.values, "-o", color=S[i], lw=1.2, ms=3.5, label=m)
        ax[k].set_xticks(np.arange(6))
        ax[k].set_xticklabels(["12d", "1m", "3m", "6m", "12m", "20m"])
        ax[k].set_title(f"{c} (Binance, test: Sep–Dec 2024)", fontsize=8)
        ax[k].set_xlabel("Training window")
    ax[0].set_ylabel("PR-AUC (adaptive target)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curve.pdf")
    plt.close(fig)


if __name__ == "__main__":
    lob, bn, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    which = sys.argv[4] if len(sys.argv) > 4 else "all"
    if which in ("all", "drift"):
        fig_drift(bn, out)
    if which in ("all", "pr"):
        fig_pr(lob, bn, out)
    if which in ("all", "learning"):
        fig_learning(out)
    print("ok")
