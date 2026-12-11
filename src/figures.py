"""Figures for the revised paper. Usage: python -I src/figures.py LOB_DIR OUT_DIR
LOB_DIR holds BTC_1min.csv etc.; results are read from results/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "serif"})
COINS = ["BTC", "ETH", "ADA"]
R = Path("results")


def bars(ax, groups, series, values, colors, width=0.8):
    n = len(series)
    w = width / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * w, values[i], w * 0.92, color=colors[i], label=s, edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)


def fig_price(lob, out):
    df = pd.read_csv(Path(lob) / "BTC_1min.csv", usecols=["system_time", "midpoint"], parse_dates=["system_time"])
    r = np.log(df.midpoint).diff()
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True)
    ax[0].plot(df.system_time, df.midpoint, color=S[0], lw=0.8)
    ax[0].set_ylabel("BTC mid-price (USD)")
    ax[1].plot(df.system_time, r.rolling(20).std() * 1e4, color=S[0], lw=0.6)
    ax[1].set_ylabel("20-min volatility (bp)")
    ax[1].tick_params(axis="x", rotation=30)
    fig.savefig(out / "fig_price_vol.pdf")
    plt.close(fig)


def fig_leak(out):
    known, fut = [], []
    for c in COINS:
        d = json.loads((R / f"{c}_1min" / "leak_diagnostics.json").read_text())
        known.append(d["share_of_paper_positives_determined_at_t"] * 100)
        fut.append(d["share_of_paper_positives_from_future_return_only"] * 100)
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    x = np.arange(3)
    ax.bar(x, known, 0.55, color=S[1], label="Known at time $t$ ($\\sigma_t>\\sigma_{thr}$)", edgecolor="white")
    ax.bar(x, fut, 0.55, bottom=known, color=S[0], label="Genuinely future (large $|R_t^{(H)}|$ only)", edgecolor="white")
    for i in range(3):
        ax.text(i, known[i] / 2, f"{known[i]:.0f}%", ha="center", va="center", color="white", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(COINS)
    ax.set_ylabel("Share of positive labels (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=7)
    fig.savefig(out / "fig_leak_composition.pdf")
    plt.close(fig)


def fig_paper_target(out):
    naive, xgb = [], []
    for c in COINS:
        d = pd.read_csv(R / f"{c}_1min" / "summary_paper_protocol.csv")
        d = d[d.target == "paper_volaware_LEAKY"].set_index("model")
        naive.append(d.loc["naive_current_vol", "pr_auc"])
        xgb.append(d.loc["xgb_all", "pr_auc"])
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    bars(ax, COINS, ["Current volatility (no learning)", "XGBoost (original setup)"], [naive, xgb], S[:2], 0.6)
    ax.set_ylabel("PR-AUC (fold mean)")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=1, fontsize=7)
    fig.savefig(out / "fig_paper_target.pdf")
    plt.close(fig)


def fig_step2(out):
    models = ["naive_current_vol", "garch11", "logit_har", "xgb_har", "logit_full_no_lob", "xgb_full_no_lob"]
    labels = ["Naive", "GARCH", "Logit\nHAR", "XGB\nHAR", "Logit\nfull", "XGB\nfull"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    for k, (pref, title) in enumerate([("LOB_", "12-day Coinbase LOB (2021)"),
                                       ("BINANCE_", "2-year Binance (2023–2024)")]):
        vals = []
        for c in COINS:
            name = pref + (c if pref == "LOB_" else c + "USDT")
            d = pd.read_csv(R / "step2" / name / "summary.csv")
            d = d[d.target == "future_vol"].set_index("model")
            g = d.loc["garch11", "pr_auc"]
            vals.append([d.loc[m, "pr_auc"] / g for m in models])
        x = np.arange(len(models))
        for i, c in enumerate(COINS):
            ax[k].plot(x + (i - 1) * 0.18, vals[i], "o", ms=5, color=S[i], label=c,
                       markeredgecolor="white", markeredgewidth=0.8)
        ax[k].set_xticks(x)
        ax[k].set_xticklabels(labels)
        ax[k].axhline(1.0, color=TXT2, lw=0.8, ls="--")
        ax[k].set_title(title, fontsize=8, color=TXT)
        ax[k].set_ylim(0.45, 1.2)
    ax[0].set_ylabel("PR-AUC relative to GARCH(1,1)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, 1.06))
    fig.savefig(out / "fig_step2_relative.pdf")
    plt.close(fig)


if __name__ == "__main__":
    lob, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_price(lob, out)
    fig_leak(out)
    fig_paper_target(out)
    fig_step2(out)
    print("ok")
