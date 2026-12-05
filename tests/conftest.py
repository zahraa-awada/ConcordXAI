"""Fixtures shared by several test files."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression


# A tiny dataset (4 features, label in the last column), a training file without the label, and a model.
# Small enough that SHAP and LIME run in a few seconds.
@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["age", "income", "debt"])
    X["income_copy"] = X["income"] * 2 + rng.normal(scale=0.01, size=40)  # correlated with income
    y = (X["income"] - X["debt"] > 0).astype(int)
    X.assign(label=y).to_csv(tmp_path / "data.csv", index=False)
    X.iloc[:30].to_csv(tmp_path / "train.csv", index=False)
    joblib.dump(LogisticRegression().fit(X, y), tmp_path / "model.joblib")
    return tmp_path


# The application log goes to a temporary folder during tests, never to the user's home folder.
@pytest.fixture(autouse=True)
def log_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("CONCORDXAI_LOG_DIR", str(tmp_path / "logs"))