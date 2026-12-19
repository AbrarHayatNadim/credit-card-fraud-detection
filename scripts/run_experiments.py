"""Run every experiment and write results/ (metrics) and results/scores.npz (for figures).

    python scripts/run_experiments.py

Part A  2019 replication: balanced undersampled data, 10-fold cross-validation,
        seven classifiers, metrics with fraud as the positive class.
Part B  2026 study: time-ordered split, full imbalanced data, three models,
        threshold chosen on validation by net savings, tested once.
Part C  The lesson: a model trained the 2019 way, tested on real (imbalanced) traffic.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraud import data, metrics, models  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def part_a(df):
    bal = data.balanced_undersample(df)
    X, y = data.xy(bal)
    cv = StratifiedKFold(10, shuffle=True, random_state=models.SEED)
    rows = []
    for name, m in models.paper_2019_models().items():
        pred = cross_val_predict(m, X, y, cv=cv)
        tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        rows.append({"model": name,
                     "accuracy": (tp + tn) / len(y),
                     "sensitivity_recall": tp / (tp + fn),
                     "specificity": tn / (tn + fp),
                     "precision": tp / (tp + fp)})
        print(f"  A {name:5s} acc={rows[-1]['accuracy']:.3f} prec={rows[-1]['precision']:.3f}")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "part_a_2019_replication.csv", index=False)
    return res


def part_b(train, val, test):
    Xtr, ytr = data.xy(train); Xva, yva = data.xy(val); Xte, yte = data.xy(test)
    amt_va, amt_te = val["Amount"].to_numpy(), test["Amount"].to_numpy()
    results, scores, fitted = {}, {}, {}
    for name, m in models.full_data_models().items():
        t0 = time.time()
        m.fit(Xtr, ytr)
        s_va = m.predict_proba(Xva)[:, 1]
        s_te = m.predict_proba(Xte)[:, 1]
        t = metrics.best_threshold(yva, s_va, amt_va)
        results[name] = metrics.summary(yte, s_te, amt_te, t)
        results[name]["fit_seconds"] = round(time.time() - t0, 1)
        scores[name] = s_te
        fitted[name] = m
        r = results[name]
        print(f"  B {name:20s} PR-AUC={r['pr_auc']:.3f} ROC-AUC={r['roc_auc']:.3f} "
              f"P={r['precision']:.3f} R={r['recall']:.3f} ({r['fit_seconds']}s)")
    return results, scores, fitted


def part_c(train, test):
    """Train on a balanced undersample of the training period, test on real traffic."""
    bal = data.balanced_undersample(train)
    X, y = data.xy(bal); Xte, yte = data.xy(test)
    out = {}
    for name in ["LR", "RF"]:
        m = models.paper_2019_models()[name].fit(X, y)
        pred = m.predict(Xte)
        tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
        fn = int(((pred == 0) & (yte == 1)).sum())
        out[name] = {"precision_on_real_test": tp / (tp + fp), "recall_on_real_test": tp / (tp + fn),
                     "alerts": tp + fp, "frauds_caught": tp, "frauds_in_test": int(yte.sum())}
        print(f"  C {name} precision on real traffic={out[name]['precision_on_real_test']:.3f}")
    return out


def main():
    df = data.load()
    train, val, test = data.time_split(df)
    info = {"rows": len(df), "frauds": int(df["Class"].sum()),
            "fraud_rate": float(df["Class"].mean()),
            "amount_mean": float(df["Amount"].mean()), "amount_max": float(df["Amount"].max()),
            "split": {k: {"rows": len(d), "frauds": int(d["Class"].sum()),
                          "time_from_h": round(float(d["Time"].min()) / 3600, 1),
                          "time_to_h": round(float(d["Time"].max()) / 3600, 1)}
                      for k, d in [("train", train), ("validation", val), ("test", test)]},
            "review_cost_assumed": metrics.REVIEW_COST}
    print(info)

    print("Part A: 2019 replication")
    a = part_a(df)
    print("Part B: 2026 study")
    b, scores, fitted = part_b(train, val, test)
    print("Part C: balanced training, real test")
    c = part_c(train, test)

    # Which features does the best model rely on? (permutation importance on validation)
    best = max(b, key=lambda k: b[k]["pr_auc"])
    Xva, yva = data.xy(val)
    pi = permutation_importance(fitted[best], Xva, yva, scoring="average_precision",
                                n_repeats=5, random_state=models.SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": data.FEATURES, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.round(5).to_csv(OUT / "feature_importance.csv", index=False)

    json.dump({"dataset": info, "best_model": best, "part_b_2026": b, "part_c_lesson": c},
              open(OUT / "metrics.json", "w"), indent=2)
    _, _, test_df = train, val, test
    np.savez_compressed(OUT / "scores.npz", y=data.xy(test)[1], amount=test["Amount"].to_numpy(),
                        **{k.replace(" ", "_"): v for k, v in scores.items()})
    print("best:", best)


if __name__ == "__main__":
    main()
