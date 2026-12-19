"""Annotated, large-type figures for the talk slides (figures/slides/).

    python scripts/make_slide_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_figures as mf  # noqa: E402

OUT = ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"
INK, INK2, GRID, BLUE, ORANGE, AQUA = mf.INK, mf.INK2, mf.GRID, mf.BLUE, mf.ORANGE, mf.AQUA
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 14,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13})
ARROW = dict(arrowstyle="-|>", color=INK, lw=1.8, shrinkA=4, shrinkB=6)
BOX = dict(boxstyle="round,pad=0.45", fc="white", ec=INK2, lw=1)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white", dpi=170)
    plt.close(fig)
    print("wrote", name)


def waffle():
    """1,000 squares; fraud is 0.17%, about 2 of them."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    cols, rows = 50, 20
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    ax.scatter(xs.ravel(), ys.ravel(), marker="s", s=58, color=BLUE, alpha=0.85, linewidths=0)
    fraud = [(46, 3), (47, 3)]
    for x, y in fraud:
        ax.scatter([x], [y], marker="s", s=58, color=ORANGE, zorder=3, linewidths=0)
    ax.annotate("Fraud: about 2 in every 1,000\n(0.17% of 284,807 transactions)",
                xy=(46.5, 3), xytext=(31, -5.2), fontsize=15, color=INK, bbox=BOX,
                arrowprops=ARROW, annotation_clip=False)
    ax.set_xlim(-1, cols); ax.set_ylim(-7.5, rows)
    ax.axis("off")
    ax.set_title("Each square is one transaction (1,000 shown)", loc="left")
    save(fig, "s_waffle")


def collapse(m):
    a = pd.read_csv(RES / "part_a_2019_replication.csv").set_index("model")
    c = m["part_c_lesson"]
    vals = [a.loc["RF", "precision"] * 100, c["RF"]["precision_on_real_test"] * 100]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar([0, 1], vals, color=[BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=20, fontweight="bold", color=INK)
    ax.set_xticks([0, 1], ["Balanced test set\n(how 2019 evaluated)", "Real traffic\n(0.13% fraud)"])
    ax.set_ylabel("Precision of the random forest (%)")
    ax.set_ylim(0, 120)
    ax.grid(axis="x", visible=False)
    ax.text(0.5, 111, "Same model, same training. Only the test data changed.", ha="center", fontsize=14, color=INK2)
    ax.annotate("824 alerts to catch 64 frauds:\nabout 12 of every 13 alerts are false", xy=(1, 18), xytext=(1, 48),
                fontsize=14, bbox=BOX, arrowprops=ARROW, ha="center")
    save(fig, "s_collapse")


def pr(m, scores):
    y = scores["y"]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for name, color in mf.MODEL_COLORS.items():
        p, r, _ = precision_recall_curve(y, scores[name.replace(" ", "_")])
        ax.plot(r, p, color=color, lw=2.6, label=f"{name}  (PR-AUC {m['part_b_2026'][name]['pr_auc']:.2f})")
    rf = m["part_b_2026"]["Random forest"]
    ax.plot(rf["recall"], rf["precision"], "o", ms=13, color=ORANGE, mec="white", mew=2.5, zorder=5)
    ax.annotate(f"Chosen operating point (random forest)\ncatches {rf['tp']} of 75 frauds, {rf['fp']} false alarms",
                xy=(rf["recall"], rf["precision"]), xytext=(0.06, 0.42), bbox=BOX, arrowprops=ARROW, fontsize=14)
    ax.set_xlabel("Recall: share of frauds caught")
    ax.set_ylabel("Precision: share of alerts\nthat are real fraud")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.04)
    ax.legend(loc="lower left", frameon=False)
    save(fig, "s_precision_recall")


def savings(m, scores):
    y, amount = scores["y"], scores["amount"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for name, color in mf.MODEL_COLORS.items():
        s = scores[name.replace(" ", "_")]
        o = np.argsort(-s)
        sav = np.cumsum(amount[o] * (y[o] == 1)) - 5.0 * np.arange(1, len(s) + 1)
        ax.plot(np.arange(1, 251), sav[:250], color=color, lw=2.6, label=name)
        r = m["part_b_2026"][name]
        ax.plot(r["alerts"], r["net_savings"], "o", ms=11, color=color, mec="white", mew=2.5, zorder=5)
    gb, rf = m["part_b_2026"]["Gradient boosting"], m["part_b_2026"]["Random forest"]
    ax.annotate(f"Gradient boosting saves most: ${gb['net_savings']:,.0f}\n(more alerts, but catches larger frauds)",
                xy=(gb["alerts"], gb["net_savings"]), xytext=(120, 5900), bbox=BOX, arrowprops=ARROW, fontsize=13)
    ax.annotate(f"Random forest: best PR-AUC,\nsaves ${rf['net_savings']:,.0f}",
                xy=(rf["alerts"], rf["net_savings"]), xytext=(140, 2300), bbox=BOX, arrowprops=ARROW, fontsize=13)
    ax.set_xlabel("Alerts sent to analysts (highest risk first)")
    ax.set_ylabel("Net savings (USD)")
    ax.set_ylim(-300, 7200)
    ax.legend(loc="lower right", frameon=False)
    ax.text(0.01, 0.97, "Assumes $5 review cost per alert (illustrative)", transform=ax.transAxes, fontsize=11, color=INK2, va="top")
    save(fig, "s_savings")


def confusion(m):
    r = m["part_b_2026"]["Random forest"]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    cells = {(0, 0): (r["tn"], "Legitimate, passed", "#eef4fb"), (0, 1): (r["fp"], "False alarms", "#fdeee6"),
             (1, 0): (r["fn"], "Frauds missed", "#fdeee6"), (1, 1): (r["tp"], "Frauds caught", "#dcefe8")}
    for (i, j), (v, lab, col) in cells.items():
        ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, fc=col, ec="white", lw=4))
        ax.text(j + 0.5, 1 - i + 0.58, f"{v:,}", ha="center", fontsize=26, fontweight="bold", color=INK)
        ax.text(j + 0.5, 1 - i + 0.3, lab, ha="center", fontsize=14, color=INK2)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["Model passed", "Model flagged"]); ax.set_yticks([1.5, 0.5], ["Truly\nlegitimate", "Truly\nfraud"])
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Random forest on the last 7.7 hours (56,962 transactions)", loc="left", fontsize=14)
    save(fig, "s_confusion")


def main():
    m = json.load(open(RES / "metrics.json"))
    scores = dict(np.load(RES / "scores.npz"))
    waffle(); collapse(m); pr(m, scores); savings(m, scores); confusion(m)


if __name__ == "__main__":
    main()
