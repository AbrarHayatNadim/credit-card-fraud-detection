# Method, step by step

Each step names the file that does it.

## 1. Get the data (`data/README.md`)
I used the public ULB/Worldline dataset rather than collecting data myself. Real card data is confidential, and this dataset is the standard public benchmark. The bank released 28 PCA components (V1–V28) instead of the raw fields, plus Time (seconds from the first transaction), Amount and Class (1 = fraud).

## 2. Explore (`scripts/make_figures.py`, figures 01–03)
- **Imbalance:** 492 frauds in 284,807 rows (0.17%).
- **Amounts:** heavily right-skewed. 40% of frauds are under $2, against 16% of legitimate transactions.
- **Time of day:** fraud rate peaks in hours 2–4 of the day, when volume is lowest.

## 3. Engineer features (`src/fraud/data.py: load`)
- `log_amount = log(1 + Amount)` reduces the skew for the linear models.
- `hour = (Time mod 86,400) / 3,600` captures the daily cycle.
- V1–V28 are used unchanged.

## 4. Split by time (`src/fraud/data.py: time_split`)
Sort by Time, then take the first 70% for training (hours 0–36.9), the next 10% for validation (36.9–40.3) and the last 20% for testing (40.3–48.0). This mimics deployment: train on the past, score the future.

## 5. Train (`src/fraud/models.py: full_data_models`)
- Logistic regression with standardisation and balanced class weights.
- Random forest (200 trees, balanced subsample weights).
- Histogram gradient boosting with early stopping.

All are trained on the full, imbalanced training period.

## 6. Choose a decision threshold (`src/fraud/metrics.py: best_threshold`)
On the validation period, I try 400 thresholds and keep the one that maximises
`net savings = fraud amount caught − $5 × number of alerts`.
The threshold is then frozen.

## 7. Test once (`src/fraud/metrics.py: summary`)
On the test period I report:
- PR-AUC with a 200-sample bootstrap 95% CI;
- ROC-AUC;
- recall when only 0.1% of legitimate transactions may be flagged;
- precision, recall, the confusion matrix and alerts at the chosen threshold;
- net savings.

## 8. Explain (`scripts/run_experiments.py`)
Permutation importance on the validation period measures how much PR-AUC drops when each feature is shuffled.

## 9. Compare with 2019 (`scripts/run_experiments.py: part_a, part_c`)
- **Part A** re-runs the paper's design: a balanced undersample, 10-fold CV and seven classifiers.
- **Part C** trains the 2019 way (on a balanced undersample of the training period) and then scores the real test period. This shows the drop in precision.

## 10. From experiment to paper
The 2019 paper followed the same arc: frame the problem, explore the data, compare models, then argue which models suit a bank. The 2026 work tightens each step: a realistic split, metrics for rare events, an explicit cost model and uncertainty estimates.
