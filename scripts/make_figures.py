"""Draw every figure in figures/ from data/ and results/.

    python scripts/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraud import data  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
RES = ROOT / "results"

INK, INK2, GRID = "#16202e", "#4a5668", "#e3e7ee"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
MODEL_COLORS = {"Logistic regression": BLUE, "Random forest": ORANGE, "Gradient boosting": AQUA}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def class_imbalance(df):
    counts = df["Class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    labels = ["Legitimate", "Fraud"]
    ax.barh(labels, counts.values, color=[BLUE, ORANGE], height=0.5)
    for i, v in enumerate(counts.values):
        ax.text(v + 3000, i, f"{v:,}  ({v / counts.sum():.2%})", va="center", color=INK)
    ax.set_xlim(0, counts.max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Transactions")
    ax.set_title("Only 492 of 284,807 transactions are fraud")
    ax.invert_yaxis()
    save(fig, "01_class_imbalance")


def amount_by_class(df):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    edges = np.linspace(0, np.log1p(26000), 45)
    for cls, color, name in [(0, BLUE, "Legitimate"), (1, ORANGE, "Fraud")]:
        a = np.log1p(df.loc[df["Class"] == cls, "Amount"])
        ax.hist(a, bins=edges, weights=np.full(len(a), 100 / len(a)), histtype="step",
                linewidth=2, color=color, label=name)
    ticks = [0, 1, 10, 100, 1000, 10000]
    ax.set_xticks(np.log1p(ticks), [f"${t:,}" for t in ticks])
    ax.set_xlabel("Transaction amount (log scale)")
    ax.set_ylabel("Share of the class (%)")
    f = df.loc[df["Class"] == 1, "Amount"]; l = df.loc[df["Class"] == 0, "Amount"]
    ax.set_title(f"{(f < 2).mean():.0%} of frauds are under $2, vs {(l < 2).mean():.0%} of legitimate")
    ax.legend()
    save(fig, "02_amount_by_class")


def fraud_by_hour(df):
    h = df.assign(h=df["hour"].astype(int)).groupby("h")["Class"].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(h.index, h.values, color=ORANGE, width=0.8)
    ax.set_xlabel("Hour since the start of the day (approximate; real clock time not published)")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate peaks in hours 2-4, when transaction volume is lowest")
    ax.set_xticks(range(0, 24, 3))
    ax.grid(axis="x", visible=False)
    save(fig, "03_fraud_rate_by_hour")


def pr_curves(scores, m):
    y = scores["y"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for name, color in MODEL_COLORS.items():
        p, r, _ = precision_recall_curve(y, scores[name.replace(" ", "_")])
        auc = m["part_b_2026"][name]["pr_auc"]
        ax.plot(r, p, color=color, linewidth=2, label=f"{name} (PR-AUC {auc:.2f})")
    ax.axhline(y.mean(), color=INK2, linestyle="--", linewidth=1)
    ax.text(0.02, y.mean() + 0.02, f"Random guess ({y.mean():.2%})", color=INK2, fontsize=9)
    ax.set_xlabel("Recall (share of frauds caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03)
    ax.set_title("Precision-recall on the last 7.7 hours (75 frauds)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.08))
    save(fig, "04_precision_recall")


def balanced_vs_real(m):
    a = pd.read_csv(RES / "part_a_2019_replication.csv").set_index("model")
    c = m["part_c_lesson"]
    models = ["LR", "RF"]
    names = {"LR": "Logistic regression", "RF": "Random forest"}
    cv = [a.loc[k, "precision"] * 100 for k in models]
    real = [c[k]["precision_on_real_test"] * 100 for k in models]
    x = np.arange(len(models)); w = 0.34
    fig, ax = plt.subplots(figsize=(7, 3.8))
    b1 = ax.bar(x - w / 2 - 0.01, cv, w, color=BLUE, label="Balanced test (the 2019 setup)")
    b2 = ax.bar(x + w / 2 + 0.01, real, w, color=ORANGE, label="Real traffic (0.13% fraud)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"{bar.get_height():.1f}%", ha="center", color=INK, fontsize=10)
    ax.set_xticks(x, [names[k] for k in models])
    ax.set_ylabel("Precision (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.set_title("Same model, same training: precision collapses on real traffic")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "05_balanced_vs_real")


def confusion(scores, m):
    best = m["best_model"]
    r = m["part_b_2026"][best]
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    shade = np.array([[0.15, 0.55], [0.55, 0.9]])
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=1.4)
    labels = [["Correctly passed", "False alarm"], ["Missed fraud", "Fraud caught"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    color=INK, fontsize=11)
    ax.set_xticks([0, 1], ["Passed", "Flagged"]); ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_xlabel("Model decision"); ax.set_ylabel("Truth")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{best}: test-period decisions")
    save(fig, "06_confusion_matrix")


def savings_vs_alerts(scores, m):
    y, amount = scores["y"], scores["amount"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, color in MODEL_COLORS.items():
        s = scores[name.replace(" ", "_")]
        order = np.argsort(-s)
        caught = np.cumsum(amount[order] * (y[order] == 1))
        n = np.arange(1, len(s) + 1)
        sav = caught - 5.0 * n
        k = 400
        ax.plot(n[:k], sav[:k], color=color, linewidth=2, label=name)
        r = m["part_b_2026"][name]
        ax.plot(r["alerts"], r["net_savings"], "o", color=color, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
    ax.set_xlabel("Alerts sent to analysts (highest-risk first)")
    ax.set_ylabel("Net savings (USD)")
    ax.set_title("Net savings vs. analyst workload (dots: chosen threshold)")
    ax.text(0.99, 0.02, "Assumes $5 review cost per alert; illustrative", transform=ax.transAxes,
            ha="right", color=INK2, fontsize=9)
    ax.legend(loc="center right")
    save(fig, "07_savings_vs_alerts")


def importance():
    imp = pd.read_csv(RES / "feature_importance.csv").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color=BLUE, height=0.6,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_title("Top 10 features the best model relies on")
    save(fig, "08_feature_importance")


def main():
    df = data.load()
    m = json.load(open(RES / "metrics.json"))
    scores = dict(np.load(RES / "scores.npz"))
    class_imbalance(df); amount_by_class(df); fraud_by_hour(df)
    pr_curves(scores, m); balanced_vs_real(m); confusion(scores, m)
    savings_vs_alerts(scores, m); importance()


if __name__ == "__main__":
    main()
