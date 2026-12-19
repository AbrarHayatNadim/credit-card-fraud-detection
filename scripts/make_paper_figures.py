"""Recreate the figures of the 2019 paper (Figs. 1, 3, 4, 5, 6) from the data.
Fig. 2 (system workflow) is a hand-drawn diagram: figures/paper2019/fig2_system_progress.svg

    python scripts/make_paper_figures.py

All figures use the 2019 setup: a balanced undersample (all 492 frauds and 492
random legitimate transactions, seed 42), except Fig. 1 and the left panel of
Fig. 3, which use the full dataset.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, plot_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fraud import data, models  # noqa: E402
import make_figures as mf  # noqa: E402  (shared colours and style)

OUT = ROOT / "figures" / "paper2019"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, BLUE, ORANGE = mf.INK, mf.INK2, mf.BLUE, mf.ORANGE


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def fig1_share(df):
    """Paper Fig. 1: share of legitimate and fraudulent transactions (a pie in 2019).
    A donut with the fraud slice called out, since a 0.17% slice is invisible otherwise."""
    n = df["Class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.pie(n.values, colors=[BLUE, ORANGE], startangle=90, counterclock=False,
           wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2})
    ax.text(0, 0.08, f"{n[1] / n.sum():.2%}", ha="center", fontsize=22, fontweight="bold", color=ORANGE)
    ax.text(0, -0.16, "fraud", ha="center", fontsize=12, color=INK2)
    ax.legend([f"Legitimate: {n[0]:,} ({n[0] / n.sum():.2%})", f"Fraud: {n[1]:,} ({n[1] / n.sum():.2%})"],
              loc="center left", bbox_to_anchor=(0.98, 0.5))
    ax.set_title("Fig. 1  Legitimate vs. fraudulent transactions", loc="left")
    save(fig, "fig1_class_share")


def fig3_heatmap(df, bal):
    """Paper Fig. 3: correlation heatmap. Shown for the full and the balanced data,
    because the paper's point (imbalance hides correlation with Class) needs both."""
    cols = data.PCA_COLS + ["log_amount", "hour", "Class"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, d, title in [(axes[0], df, "Full data (0.17% fraud)"), (axes[1], bal, "Balanced sample (50% fraud)")]:
        c = d[cols].corr().to_numpy()
        im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), [x.replace("log_amount", "amount") for x in cols], rotation=90, fontsize=7)
        ax.set_yticks(range(len(cols)), [x.replace("log_amount", "amount") for x in cols], fontsize=7)
        ax.grid(False)
        ax.set_title(title, fontsize=12)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Pearson correlation")
    fig.suptitle("Fig. 3  Correlation heatmap: features only correlate visibly with Class once the data is balanced",
                 x=0.06, ha="left", fontsize=13, fontweight="bold", color=INK)
    save(fig, "fig3_heatmap")


def fig4_tsne(bal):
    """Paper Fig. 4: t-SNE of the balanced sample."""
    X, y = data.xy(bal)
    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(
        StandardScaler().fit_transform(X))
    fig, ax = plt.subplots(figsize=(6.6, 5))
    ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=14, color=BLUE, alpha=0.75, label="Legitimate", linewidths=0)
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=14, color=ORANGE, alpha=0.75, label="Fraud", linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE dimension 1"); ax.set_ylabel("t-SNE dimension 2")
    ax.legend(loc="best")
    ax.set_title("Fig. 4  t-SNE of the balanced sample (984 transactions)")
    save(fig, "fig4_tsne")


def fig5_auc_boxplot(bal):
    """Paper Fig. 5: ROC-AUC across cross-validation folds for each classifier."""
    X, y = data.xy(bal)
    cv = StratifiedKFold(10, shuffle=True, random_state=models.SEED)
    names, scores = [], []
    for name, m in models.paper_2019_models().items():
        s = cross_val_score(m, X, y, cv=cv, scoring="roc_auc")
        names.append(name); scores.append(s)
        print(f"  {name}: ROC-AUC {s.mean():.3f} ± {s.std():.3f}")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bp = ax.boxplot(scores, patch_artist=True, widths=0.5, medianprops={"color": INK, "linewidth": 1.5},
                    boxprops={"facecolor": "#e8f1f8", "edgecolor": "#1f5f8b"},
                    whiskerprops={"color": "#1f5f8b"}, capprops={"color": "#1f5f8b"},
                    flierprops={"marker": "o", "markersize": 4, "markerfacecolor": INK2, "markeredgecolor": INK2})
    ax.set_xticks(range(1, len(names) + 1), [n if n != "GB" else "GB*" for n in names])
    ax.set_ylabel("ROC-AUC (10 folds)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Fig. 5  Comparison of algorithms: ROC-AUC across folds (balanced data)")
    ax.text(0.99, 0.02, "*GB stands in for XGBoost", transform=ax.transAxes, ha="right", fontsize=9, color=INK2)
    save(fig, "fig5_algorithm_comparison")
    return dict(zip(names, scores))


def fig6_tree(bal):
    """Paper Fig. 6: decision visualisation, a shallow decision tree on the balanced sample."""
    X, y = data.xy(bal)
    t = DecisionTreeClassifier(max_depth=2, random_state=models.SEED).fit(X, y)
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_tree(t, feature_names=[f.replace("log_amount", "log(amount)") for f in data.FEATURES],
              class_names=["legitimate", "fraud"], filled=False, rounded=True, impurity=True,
              proportion=False, fontsize=10, ax=ax)
    for txt in ax.texts:
        bb = txt.get_bbox_patch()
        if bb is not None:
            bb.set_facecolor("#e8f1f8"); bb.set_edgecolor("#1f5f8b")
    ax.set_title("Fig. 6  Decision visualisation: a depth-2 decision tree on the balanced sample")
    save(fig, "fig6_decision_tree")


def main():
    df = data.load()
    bal = data.balanced_undersample(df)
    fig1_share(df); fig3_heatmap(df, bal); fig4_tsne(bal)
    s = fig5_auc_boxplot(bal); fig6_tree(bal)
    import json
    json.dump({k: {"mean": float(v.mean()), "std": float(v.std()), "folds": [float(x) for x in v]}
               for k, v in s.items()}, open(ROOT / "results" / "part_a_roc_auc_folds.json", "w"), indent=2)


if __name__ == "__main__":
    main()
