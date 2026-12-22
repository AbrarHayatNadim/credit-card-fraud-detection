# Credit card fraud detection: 2019 study and 2026 re-implementation

**Abrar Hayat Nadim** · [Project page](https://abrarhayatnadim.github.io/research/credit-card-fraud/) · [Explained simply (English + বাংলা)](https://abrarhayatnadim.github.io/research/credit-card-fraud/explained/) · [Slides (PDF)](docs/slides.pdf) · [LinkedIn](https://www.linkedin.com/in/abrarhayatnadim/)

This repository accompanies my first-author paper and revisits it with a stricter evaluation:

> A. H. Nadim, I. M. Sayem, A. Mutsuddy and M. S. Chowdhury, "Analysis of Machine Learning Techniques for Credit Card Fraud Detection," *2019 International Conference on Machine Learning and Data Engineering (iCMLDE)*, Taipei, 2019, pp. 42–47. [doi:10.1109/iCMLDE49015.2019.00019](https://doi.org/10.1109/iCMLDE49015.2019.00019)

**Note on provenance.** The original 2019 code was not preserved. Everything here was re-implemented in 2026 from the paper's description, then extended. Section A re-runs the 2019 setup; Sections B and C are new.

![Pipeline](figures/00_pipeline.svg)

## The question

Card fraud is rare: 492 of 284,807 transactions in the public ULB dataset (0.17%). A model can be 99.8% "accurate" by never flagging anything. The useful questions for a bank are different: **how many frauds are caught, how many alerts do analysts have to review to catch them, and how much money does that save?**

## What I found

| | 2019 setup (balanced data, 10-fold CV) | 2026 setup (real imbalance, tested on the last 7.7 hours) |
|---|---|---|
| Random forest precision | 97.2% | 83.8% at the chosen threshold |
| Same model, trained the 2019 way, run on real traffic | — | **7.8%** (824 alerts to catch 64 frauds) |

1. **Balanced test sets flatter models.** Trained and tested on a 50/50 sample (as in 2019), every model reaches 92–99% precision. The same random forest, trained the same way but run on real traffic, has 7.8% precision: about 12 of every 13 alerts are false alarms. ([figure](figures/05_balanced_vs_real.png))
2. **Trained on the real imbalance and tested on later data,** the random forest catches 57 of 75 frauds (76%) with 11 false alarms among 56,887 legitimate transactions. ([figure](figures/06_confusion_matrix.png))
3. **"Best" depends on the goal.** Random forest has the highest PR-AUC (0.81), but gradient boosting saves the most money under the cost assumption ($5,488 vs $4,751), because it catches more high-value frauds at the cost of more alerts. ([figure](figures/07_savings_vs_alerts.png))
4. With only 75 frauds in the test period, the 95% confidence intervals for PR-AUC overlap for all three models (see `results/metrics.json`), so none is clearly better than the others on this dataset.

### 2026 results (test period, fraud = positive class)

| Model | PR-AUC (95% CI) | ROC-AUC | Recall at 0.1% FPR | Precision | Recall | Alerts | Net savings* |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.77 (0.68–0.86) | 0.985 | 0.80 | 0.82 | 0.71 | 65 | $4,438 |
| Random forest | 0.81 (0.74–0.90) | 0.955 | 0.80 | 0.84 | 0.76 | 68 | $4,751 |
| Gradient boosting | 0.78 (0.70–0.87) | 0.982 | 0.79 | 0.62 | 0.77 | 94 | $5,488 |

\*Net savings = fraud amount caught − $5 per alert. The $5 review cost is an illustrative assumption, not a bank's figure. Thresholds were chosen on the validation period only (33 frauds), then applied once to the test period.

### Section A: 2019 setup re-run (balanced sample, 10-fold CV, fraud = positive)

| Model | Accuracy | Recall | Specificity | Precision |
|---|---|---|---|---|
| LR | 0.939 | 0.900 | 0.978 | 0.976 |
| LDA | 0.911 | 0.839 | 0.982 | 0.979 |
| KNN | 0.926 | 0.868 | 0.984 | 0.982 |
| CART | 0.921 | 0.919 | 0.923 | 0.922 |
| SVM | 0.933 | 0.874 | 0.992 | 0.991 |
| RF | 0.940 | 0.907 | 0.974 | 0.972 |
| GB (in place of XGBoost) | 0.942 | 0.915 | 0.970 | 0.968 |

These differ from Table I of the paper. The paper's confusion matrix (Table II) treats *legitimate* transactions as the positive class, and the sampling and folds were not fully specified, so exact numbers cannot be reproduced. See [docs/paper_2019.md](docs/paper_2019.md) for a point-by-point comparison.

## Figures

| | |
|---|---|
| ![](figures/01_class_imbalance.png) | ![](figures/02_amount_by_class.png) |
| ![](figures/03_fraud_rate_by_hour.png) | ![](figures/04_precision_recall.png) |
| ![](figures/05_balanced_vs_real.png) | ![](figures/06_confusion_matrix.png) |
| ![](figures/07_savings_vs_alerts.png) | ![](figures/08_feature_importance.png) |

## Figures from the 2019 paper, recreated

The six figures of the published paper, regenerated from the data with `scripts/make_paper_figures.py` (Fig. 2 is a redrawn diagram). They use the 2019 setup: a balanced sample of all 492 frauds plus 492 random legitimate transactions.

| | |
|---|---|
| ![](figures/paper2019/fig1_class_share.png) **Fig. 1** Class share. A donut replaces the original pie; the 0.17% fraud slice is too thin to see, so the share is printed in the centre. | ![](figures/paper2019/fig2_system_progress.svg) **Fig. 2** System progress: the 2019 workflow. |
| ![](figures/paper2019/fig3_heatmap.png) **Fig. 3** Correlation heatmap for the full data and the balanced sample. The paper notes that imbalance hides correlation with Class; the two panels show it. | ![](figures/paper2019/fig4_tsne.png) **Fig. 4** t-SNE of the balanced sample: fraud forms separate clusters, with some overlap. |
| ![](figures/paper2019/fig5_algorithm_comparison.png) **Fig. 5** ROC-AUC across 10 folds for the seven classifiers (GB stands in for XGBoost). | ![](figures/paper2019/fig6_decision_tree.png) **Fig. 6** Decision visualisation: a depth-2 tree. V14 is the first split, as in the paper. |

## Run it yourself

```bash
git clone https://github.com/AbrarHayatNadim/credit-card-fraud-detection
cd credit-card-fraud-detection
pip install -r requirements.txt
# download creditcard.csv into data/ (see data/README.md)
python scripts/run_experiments.py   # about 2 minutes on a 2-core laptop
python scripts/make_figures.py
python scripts/make_paper_figures.py   # the 2019 paper's figures
```

`notebooks/01_walkthrough.ipynb` steps through the analysis. `notebooks/02_xgboost.ipynb` adds the real XGBoost model (it needs `pip install xgboost`).

## Repository layout

```
src/fraud/       data loading, time split, models, metrics
scripts/         run_experiments.py, make_figures.py
results/         metrics.json, part_a_2019_replication.csv, feature_importance.csv
figures/         2026 figures; figures/paper2019/ holds the recreated 2019 figures
notebooks/       walkthrough and XGBoost
docs/            method steps, notes on the 2019 paper
```

## Method in brief

Full step-by-step in [docs/method.md](docs/method.md).

1. **Data.** ULB/Worldline dataset, two days of September 2013 transactions. V1–V28 are PCA components released by the bank for privacy, so the original features are unknown.
2. **Features.** log(1 + Amount) and an approximate hour of day from Time.
3. **Split by time.** First 70% train, next 10% validation, last 20% test, so the model never sees the future.
4. **Models.** Class-weighted logistic regression, random forest and gradient boosting on the full, imbalanced training data.
5. **Threshold.** Picked on validation to maximise net savings, then frozen.
6. **Evaluation.** PR-AUC with bootstrap 95% CI, recall at a 0.1% false-positive rate, the confusion matrix and net savings, computed once on the test period.

## Limitations

- Two days of data and only 75 test frauds, so the estimates are uncertain.
- PCA-anonymised features limit interpretation: "V14 matters" says little about why.
- The cost model is a simple illustration; real costs include chargebacks, customer friction and analyst time.
- There is no concept-drift study because the period is too short.

## Next steps

These connect to my wider research on finance process automation:

- cost-sensitive learning with realistic, amount-dependent costs;
- drift monitoring and periodic retraining on longer data;
- routing high-risk alerts into an automated case-handling workflow (RPA plus human review).

## Citation and data

Dataset: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," IEEE SSCI, 2015. It is available on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and is not redistributed here.

Code: MIT License.
