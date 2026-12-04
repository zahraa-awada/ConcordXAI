"""Builds the three case-study examples from the raw datasets in examples/data/raw.

For each case it splits the data 70/30 (stratified, seed 42), trains a scikit-learn classifier on
the training part and saves, in examples/<case>/:

    train.csv      training data with the label column (optional)
    test.csv       test data with the label column (required)
    model.joblib   the trained model

Run from the repository root:   python examples/train_examples.py
Reading the credit data (.xls) needs an Excel reader:   pip install python-calamine xlrd

    Case            Dataset (UCI, CC BY 4.0)                        Model                  Label
    breast_cancer   Breast Cancer Wisconsin (Diagnostic)            Random forest          diagnosis
    credit          Default of Credit Card Clients                  Gradient boosting      default
    dropout         Predict Students' Dropout and Academic Success  Logistic regression    Target
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TEST_SIZE = 0.3
EXAMPLES = Path(__file__).resolve().parent
RAW = EXAMPLES / "data" / "raw"

# wdbc.data has no header: id, diagnosis, then the mean, standard error and worst value of 10 measurements.
MEASUREMENTS = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
                "concave points", "symmetry", "fractal dimension"]


def breast_cancer() -> tuple[pd.DataFrame, str]:
    columns = ["id", "diagnosis"] + [f"{kind} {m}" for kind in ("mean", "se", "worst") for m in MEASUREMENTS]
    data = pd.read_csv(RAW / "breast_cancer" / "wdbc.data", header=None, names=columns)
    data["diagnosis"] = data["diagnosis"].map({"M": "malignant", "B": "benign"})
    return data.drop(columns="id"), "diagnosis"


def credit() -> tuple[pd.DataFrame, str]:
    # The first row of the sheet holds X1..X23; the real column names are in the second row.
    try:
        data = pd.read_excel(RAW / "credit" / "default of credit card clients.xls", header=1)
    except ImportError as e:
        raise SystemExit("Reading the .xls file needs an Excel reader: pip install python-calamine xlrd") from e
    data = data.rename(columns={"default payment next month": "default"})
    return data.drop(columns="ID"), "default"


def dropout() -> tuple[pd.DataFrame, str]:
    data = pd.read_csv(RAW / "dropout" / "data.csv", sep=";")
    data.columns = data.columns.str.strip()  # one column name ends with a tab
    return data, "Target"


# Case name -> (data loader, untrained model). A different model type per case.
CASES: dict[str, tuple] = {
    "breast_cancer": (breast_cancer, RandomForestClassifier(n_estimators=200, random_state=SEED)),
    "credit": (credit, HistGradientBoostingClassifier(max_depth=4, random_state=SEED)),
    "dropout": (dropout, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
}


def build(name: str, load, model: ClassifierMixin) -> None:
    data, label = load()
    train, test = train_test_split(data, test_size=TEST_SIZE, random_state=SEED, stratify=data[label])
    model.fit(train.drop(columns=label), train[label])

    folder = EXAMPLES / name
    folder.mkdir(exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)
    joblib.dump(model, folder / "model.joblib")

    X_test, y_test = test.drop(columns=label), test[label]
    predicted = model.predict(X_test)
    majority = y_test.value_counts(normalize=True).max()
    print(f"{name:14s} {len(train):>6} train / {len(test):>5} test rows, {X_test.shape[1]} features | "
          f"accuracy {accuracy_score(y_test, predicted):.3f}, balanced {balanced_accuracy_score(y_test, predicted):.3f}, "
          f"majority baseline {majority:.3f}")


if __name__ == "__main__":
    for case, (loader, estimator) in CASES.items():
        build(case, loader, estimator)