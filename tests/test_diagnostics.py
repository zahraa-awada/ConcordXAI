import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from concordxai.core.diagnostics import correlated_pairs, model_performance


#flags near-copies and negatively correlated features, ignores the independent one, and sorts strongest first.
def test_correlated_pairs_finds_only_strong_pairs():
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    X = pd.DataFrame({
        "a": a,
        "a_copy": a + rng.normal(scale=0.05, size=300),   # almost identical to a
        "a_negative": -a,                                  # perfectly negatively correlated
        "independent": rng.normal(size=300),
    })
    pairs = correlated_pairs(X, threshold=0.8)
    found = {(p[0], p[1]) for p in pairs}
    assert found == {("a", "a_copy"), ("a", "a_negative"), ("a_copy", "a_negative")}
    assert abs(pairs[0][2]) >= abs(pairs[-1][2])            # strongest first
    assert all("independent" not in (p[0], p[1]) for p in pairs)


# A threshold outside 0-1 is rejected.
def test_correlated_pairs_rejects_bad_threshold():
    X = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]})
    with pytest.raises(ValueError):
        correlated_pairs(X, threshold=1.5)


# Returns all four scores, and a good model scores high and above the majority baseline.
def test_model_performance_values():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 2)), columns=["x0", "x1"])
    y = (X["x0"] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    perf = model_performance(model, X, y)
    assert set(perf) == {"accuracy", "balanced_accuracy", "f1", "majority_baseline"}
    assert perf["accuracy"] > 0.9
    assert perf["accuracy"] > perf["majority_baseline"]


# A model that always guesses the most common class scores exactly the majority baseline (here 3 of 4 = 0.75).
def test_majority_baseline():
    class AlwaysZero:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    y = [0, 0, 0, 1]
    perf = model_performance(AlwaysZero(), pd.DataFrame({"x": [1, 2, 3, 4]}), y)
    assert perf["majority_baseline"] == 0.75
    assert perf["accuracy"] == 0.75

# Text labels (e.g. "benign"/"malignant") work: binary F1 scores the second class.
def test_model_performance_text_labels():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 2)), columns=["x0", "x1"])
    y = np.where(X["x0"] > 0, "malignant", "benign")
    model = LogisticRegression().fit(X, y)
    perf = model_performance(model, X, y)
    assert perf["f1"] > 0.9