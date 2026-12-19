# Notes on the 2019 paper

Nadim, Sayem, Mutsuddy and Chowdhury, "Analysis of Machine Learning Techniques for Credit Card Fraud Detection," iCMLDE 2019, pp. 42–47. [doi:10.1109/iCMLDE49015.2019.00019](https://doi.org/10.1109/iCMLDE49015.2019.00019)

## What the paper did

- **Data:** the ULB credit card dataset: 284,807 transactions over two days, 0.172% fraud, mean amount $88.35, maximum $25,691.16.
- **Exploration:** class balance, amount and time distributions, a correlation heatmap, and t-SNE of the balanced sample.
- **Preparation:** Time and Amount were scaled. Random undersampling built a balanced 50/50 training set. Outliers on the most correlated features were removed at 2.5 × IQR.
- **Classifiers:** logistic regression, LDA, KNN, CART, SVM, random forest and XGBoost, evaluated with k-fold cross-validation.
- **Reported:** accuracy, sensitivity, specificity and precision (Table I). RF and XGBoost were recommended for accuracy and "business value".

## What the 2026 re-implementation changes, and why

| Issue in 2019 | Effect | 2026 change |
|---|---|---|
| Table II defines legitimate as the positive class | The "precision" in Table I is really precision for *legitimate* transactions, which is close to 1 for almost any model | Fraud is the positive class throughout |
| Evaluation on balanced data | A 50/50 test set hides the false alarms a bank would see; precision on real traffic is about 4–8% (Part C) | Test on the real 0.13% fraud rate |
| Random k-fold over two days | Later transactions help predict earlier ones | Split by time; test only on the final 20% |
| Accuracy as the headline | Meaningless at a 0.17% fraud rate | PR-AUC with confidence interval, recall at a fixed false-positive rate, net savings |
| "Business value" argued qualitatively | Not measurable | Explicit (illustrative) cost model |

The abstract describes four classifiers and the text says "six", while seven appear in Table I. The re-run uses all seven.

## Figures

All six figures are recreated in `figures/paper2019/` by `scripts/make_paper_figures.py`. Changes from the originals:
- **Fig. 1:** a donut with the percentage printed, instead of a pie whose 0.17% slice is invisible.
- **Fig. 3:** two panels (full and balanced data) so the effect of imbalance on correlation can be seen.
- **Fig. 5:** box plots of ROC-AUC over 10 folds, as in the paper, with gradient boosting standing in for XGBoost.
- **Fig. 6:** a depth-2 tree; the first split is on V14, matching the paper.

## Outlier removal

The paper removed outliers beyond 2.5 × IQR on strongly correlated features before evaluation. The re-run does not. Removing hard cases from the evaluation data makes results look better than they would be on new transactions, and real fraud often *is* the outlier.

## Why the numbers differ from Table I

Some of the paper's figures are not internally consistent. For example, CART is listed with accuracy 0.586 but sensitivity 0.885, specificity 0.91 and precision 0.94: with these, accuracy should be close to 0.9. The undersampling seed, fold count and outlier-removal details were not reported. Section A of the README therefore re-runs the *design* rather than trying to match every value.

These corrections are part of the work, not something to hide: they show how my evaluation practice has developed since 2019.
