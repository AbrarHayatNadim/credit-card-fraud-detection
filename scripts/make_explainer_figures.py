"""Small teaching pictures for the Explanation tab (figures/explained/).

    python scripts/make_explainer_figures.py

They use invented practice data, never the ULB dataset, and say so on the page.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Rectangle
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

OUT = Path(__file__).resolve().parents[1] / "figures" / "explained"
OUT.mkdir(parents=True, exist_ok=True)
INK, GREY, BLUE, ORANGE, GREEN = "#16202e", "#8492a2", "#2680e3", "#f3722c", "#2f7d5b"
plt.rcParams.update({"font.size": 12.5, "axes.titlesize": 13.5, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
                     "figure.dpi": 110})
rng = np.random.default_rng(1)


def save(f, name):
    f.savefig(OUT / f"{name}.png", facecolor="white"); plt.close(f)


def pca():
    size = rng.normal(0, 1, 130); X = np.c_[size * 2 + rng.normal(0, .45, 130), size * 1.3 + rng.normal(0, .45, 130)]
    X -= X.mean(0); V = np.linalg.svd(X, full_matrices=False)[2]; V *= np.sign(V[:, :1]); Z = X @ V.T
    f, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True)
    ax[0].scatter(*X.T, s=16, color=BLUE, alpha=.6)
    for v, l, c, t in ((V[0], 4.6, ORANGE, "V1"), (V[1], 1.7, GREEN, "V2")):
        ax[0].annotate("", v * l, (0, 0), arrowprops=dict(arrowstyle="-|>", lw=3, color=c)); ax[0].text(*(v * (l + .5)), t, color=c, fontweight="bold", ha="center", va="center", fontsize=15)
    ax[0].set(title="Before: two linked columns", xlabel="money spent", ylabel="items bought", xlim=(-6, 6), ylim=(-4.3, 4.3))
    ax[1].scatter(*Z.T, s=16, color=BLUE, alpha=.6); ax[1].set(title="After PCA: new columns V1 and V2", xlabel="V1 (most of the spread)", ylabel="V2 (what is left)", xlim=(-6, 6), ylim=(-4.3, 4.3))
    for a in ax: a.set_xticks([]); a.set_yticks([])
    save(f, "pca")


def log():
    a = np.array([1, 10, 88.35, 1000, 25691.16]); n = ["$1", "$10", "$88\n(mean)", "$1,000", "$25,691\n(max)"]
    f, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True)
    for x, v, t, fm in ((ax[0], a, "Amount as it is", "{:,.0f}"), (ax[1], np.log1p(a), "log(1 + Amount)", "{:.2f}")):
        b = x.bar(n, v, color=BLUE if x is ax[0] else ORANGE); x.bar_label(b, [fm.format(i) for i in v]); x.set_title(t); x.set_yticks([]); x.margins(y=.14)
    save(f, "log")


def sampling():
    f, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": [2.2, 1]})
    for i in range(580): ax[0].add_patch(Circle((i % 40, -(i // 40)), .36, color=ORANGE if i == 287 else "#a9c9ec"))
    ax[0].set(xlim=(-1, 40), ylim=(-15, 1), title="Real life: about 1 fraud in 579")
    for i in range(20): ax[1].add_patch(Circle((i % 5 * 1.0, -(i // 5)), .36, color=ORANGE if i % 5 in (0, 2) or i in (4, 14) else "#a9c9ec"))
    ax[1].set(xlim=(-1, 5), ylim=(-4, 1), title="Undersampled: half and half")
    for a in ax: a.set_aspect("equal"); a.axis("off")
    save(f, "sampling")


def boxplot():
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 24]); f, ax = plt.subplots(figsize=(8.8, 3.3), constrained_layout=True)
    ax.boxplot(x, orientation="horizontal", widths=.42, patch_artist=True, boxprops=dict(facecolor="#e8f1f8", edgecolor="#1f5f8b"), medianprops=dict(color=INK, lw=3), flierprops=dict(marker="o", markerfacecolor=ORANGE, markeredgecolor=ORANGE, markersize=9))
    q1, m, q3 = np.percentile(x, [25, 50, 75])
    for v, t, y in ((q1, "lower edge\n25% are below", 1.42), (m, "middle line\nmedian", .5), (q3, "upper edge\n75% are below", 1.42), (24, "dot\nfar from the rest", 1.25), (1, "whisker", .72)): ax.text(v, y, t, ha="center", va="center", fontsize=11.5)
    ax.set(ylim=(.3, 1.65), xlim=(-1, 27)); ax.set_yticks([]); ax.spines["left"].set_visible(False); save(f, "boxplot")


def correlation():
    f, ax = plt.subplots(1, 3, figsize=(9.6, 3.4), constrained_layout=True); x = rng.normal(0, 1, 90)
    for a, s, t, c in ((ax[0], .9, "close to +1: red\nup together", "#b2182b"), (ax[1], 0, "close to 0: white\nno link", GREY), (ax[2], -.9, "close to -1: blue\none up, one down", "#2166ac")):
        a.scatter(x, s * x + np.sqrt(1 - s * s) * rng.normal(0, 1, 90), s=18, color=c); a.set_title(t); a.set_xticks([]); a.set_yticks([])
    save(f, "correlation")


def toy():
    r = np.random.default_rng(4); L = np.r_[r.normal((0, 0), .75, (70, 2)), r.normal((1.9, 1.7), .35, (12, 2))]
    F = np.r_[r.normal((-2.1, 1.7), .6, (45, 2)), r.normal((-1.9, -1.2), .5, (22, 2)), r.normal((.2, .3), .5, (5, 2))]
    return np.r_[L, F], np.r_[np.zeros(len(L)), np.ones(len(F))]


def classifiers():
    X, y = toy(); M = [("LR: one straight line", LogisticRegression()), ("LDA: line between centres", LinearDiscriminantAnalysis()), ("KNN: ask 5 neighbours", KNeighborsClassifier()),
        ("CART: yes/no boxes", DecisionTreeClassifier(random_state=0)), ("SVM: widest gap, curved", SVC()), ("RF: 200 trees vote", RandomForestClassifier(200, random_state=0)), ("GB: trees fix mistakes", HistGradientBoostingClassifier(min_samples_leaf=5, random_state=0))]
    g = np.meshgrid(np.linspace(-4, 3.2, 220), np.linspace(-3, 3.4, 220)); f, ax = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True); ax = ax.ravel()
    for a, (t, m) in zip(ax, M):
        a.contourf(*g, m.fit(X, y).predict(np.c_[g[0].ravel(), g[1].ravel()]).reshape(g[0].shape), levels=[-.5, .5, 1.5], cmap=ListedColormap(["#d6e7fa", "#fde0d0"]))
        a.scatter(*X.T, c=np.where(y, ORANGE, BLUE), s=16, edgecolors="white", linewidths=.4); a.set_title(t, fontsize=12.5)
    for a in ax: a.set_xticks([]); a.set_yticks([])
    ax[7].axis("off"); ax[7].scatter([.12], [.68], s=90, color=BLUE); ax[7].text(.22, .68, "legitimate", va="center"); ax[7].scatter([.12], [.5], s=90, color=ORANGE); ax[7].text(.22, .5, "fraud", va="center"); ax[7].text(.06, .27, "background = what\nthe model decides", va="center"); ax[7].set(xlim=(0, 1), ylim=(0, 1))
    save(f, "classifiers")


def splits():
    f, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for r in range(10):
        for k in range(10): ax[0].add_patch(Rectangle((k, 9 - r), .92, .82, color=ORANGE if k == r else "#a9c9ec"))
    ax[0].set(xlim=(-.1, 10), ylim=(-.2, 10.1), title="2019: 10-fold cross-validation"); ax[0].set_xlabel("orange = tested in that round"); ax[0].set_ylabel("10 rounds")
    x = 0
    for w, c, t, z in ((36.9, "#a9c9ec", "TRAIN\nhours 0 to 36.9", INK), (3.4, "#8fcbb0", "TUNE", INK), (7.7, ORANGE, "TEST\nlast 7.7 h", "white")):
        ax[1].add_patch(Rectangle((x, .8), w - .2, 1, color=c)); ax[1].text(x + w / 2, 1.3 if t != "TUNE" else 2.05, t, ha="center", va="center", fontweight="bold", color=z, fontsize=11.5); x += w
    ax[1].annotate("", (48, .4), (0, .4), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2)); ax[1].text(24, .12, "time", ha="center"); ax[1].set(xlim=(0, 48.5), ylim=(0, 2.4), title="2026: split by time")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
    save(f, "splits")


def roc():
    y = np.array([1, 1, 0, 1, 0, 0]); s = np.array([.9, .8, .7, .6, .3, .1]); x, t, _ = roc_curve(y, s, drop_intermediate=False)
    f, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True)
    for i in range(6): ax[0].add_patch(Circle((i, 0), .4, color=ORANGE if y[i] else BLUE)); ax[0].text(i, -.75, f"{s[i]}", ha="center"); ax[0].text(i, 0, "F" if y[i] else "L", ha="center", va="center", color="white", fontweight="bold")
    ax[0].set(xlim=(-.7, 5.7), ylim=(-1.8, 1.8), title="Six payments, most suspicious first"); ax[0].set_aspect("equal"); ax[0].axis("off"); ax[0].text(2.5, 1.05, "F = fraud, L = legitimate", ha="center"); ax[0].text(2.5, -1.4, "score from the model", ha="center")
    ax[1].fill_between(x, t, step="post", color="#e8f1f8"); ax[1].step(x, t, where="post", color="#1f5f8b", lw=3); ax[1].plot([0, 1], [0, 1], "--", color=GREY); ax[1].text(.62, .5, "guessing", color=GREY); ax[1].set(title="ROC curve: area = 8/9 = 0.89", xlabel="false alarms", ylabel="frauds caught"); save(f, "roc")


for fn in (pca, log, sampling, boxplot, correlation, classifiers, splits, roc):
    fn()
print("wrote", len(list(OUT.glob("*.png"))), "pictures")
