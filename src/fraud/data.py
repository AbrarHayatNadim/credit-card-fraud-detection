"""Loading, feature engineering and splitting for the ULB credit card dataset.

The dataset (Dal Pozzolo et al., 2015) has 284,807 transactions made by
European cardholders over two days in September 2013. V1-V28 are PCA
components released by the bank; Time and Amount are the only raw fields.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "creditcard.csv"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_COLS + ["log_amount", "hour"]


def load(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and add two engineered features.

    log_amount: Amount is heavily right-skewed (mean about 88, max about 25,691),
        so log1p brings it to a scale the linear models can use.
    hour: Time is seconds since the first transaction; modulo one day gives
        an approximate hour of day (the true clock time is not published).
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and put it in data/."
        )
    df = pd.read_csv(path, dtype={c: np.float32 for c in PCA_COLS})
    df["log_amount"] = np.log1p(df["Amount"]).astype(np.float32)
    df["hour"] = ((df["Time"] % 86_400) / 3_600).astype(np.float32)
    return df


def time_split(df: pd.DataFrame, train=0.70, val=0.10):
    """Split by time: train on the earliest transactions, test on the latest.

    A random split lets a model see the future. A bank always scores
    tomorrow's transactions with a model trained on yesterday's, so the
    test set here is the last 20% of the two days.
    """
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    a, b = int(n * train), int(n * (train + val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def xy(df: pd.DataFrame):
    return df[FEATURES].to_numpy(np.float32), df["Class"].to_numpy(np.int8)


def balanced_undersample(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """The 2019 paper's sampling: every fraud plus an equal random number of legitimate rows."""
    fraud = df[df["Class"] == 1]
    legit = df[df["Class"] == 0].sample(len(fraud), random_state=seed)
    return pd.concat([fraud, legit]).sample(frac=1, random_state=seed)
