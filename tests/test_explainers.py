"""
The synthetic data has a known answer since the label depends only on x0 and x1,
so every method should rank those two features above the noise features.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from concordxai.core.explainers import explain_lime, explain_permutation, explain_shap


# Builds a small fake dataset where only x0 and x1 decide the label, and trains a model on it
@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["x0", "x1", "noise_a", "noise_b"])
    y = (3 * X["x0"] + 2 * X["x1"] + rng.normal(scale=0.3, size=n) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    return model, X, y


# Returns the positions of the two largest values (the two most important features)
def top_two(values):
    return set(np.argsort(values)[::-1][:2])


# SHAP returns a signed local table of the right size and ranks x0 and x1 as most important
def test_shap_shape_and_known_answer(data):
    model, X, _ = data
    exp = explain_shap(model, X.iloc[:30], X.iloc[30:36], seed=1, nsamples=100)
    assert exp.method == "shap" and exp.signed and exp.is_local
    assert exp.values.shape == (6, 4)
    assert top_two(exp.global_importance()) == {0, 1}


# Running SHAP twice with the same seed gives identical results (reproducibility)
def test_shap_same_seed_same_result(data):
    model, X, _ = data
    a = explain_shap(model, X.iloc[:30], X.iloc[30:33], seed=7, nsamples=50)
    b = explain_shap(model, X.iloc[:30], X.iloc[30:33], seed=7, nsamples=50)
    np.testing.assert_allclose(a.values, b.values)


# LIME returns a signed local table, has binning turned off, and ranks x0 and x1 as most important
def test_lime_shape_and_known_answer(data):
    model, X, _ = data
    exp = explain_lime(model, X, X.iloc[30:36], seed=1, num_samples=500)
    assert exp.method == "lime" and exp.signed and exp.is_local
    assert exp.values.shape == (6, 4)
    assert exp.settings["discretize_continuous"] is False
    assert top_two(exp.global_importance()) == {0, 1}


#reproducibility 
def test_lime_same_seed_same_result(data):
    model, X, _ = data
    a = explain_lime(model, X, X.iloc[30:33], seed=3, num_samples=300)
    b = explain_lime(model, X, X.iloc[30:33], seed=3, num_samples=300)
    np.testing.assert_allclose(a.values, b.values)


# Permutation importance gives one non-negative value per feature and ranks x0 and x1 highest
def test_permutation_known_answer_and_unsigned(data):
    model, X, y = data
    exp = explain_permutation(model, X, y, seed=1, n_repeats=5)
    assert exp.method == "permutation" and not exp.signed and not exp.is_local
    assert exp.values.shape == (4,)
    assert (exp.values >= 0).all()
    assert len(exp.settings["raw_importances_mean"]) == 4
    assert top_two(exp.values) == {0, 1}


# A model without predict_proba is rejected
def test_model_without_predict_proba_rejected(data):
    _, X, _ = data

    class NoProba:
        pass

    with pytest.raises(TypeError):
        explain_shap(NoProba(), X.iloc[:5], X.iloc[5:6], seed=0)


# Data whose columns don't match is rejected
def test_mismatched_columns_rejected(data):
    model, X, _ = data
    with pytest.raises(ValueError):
        explain_lime(model, X, X.iloc[:2, ::-1], seed=0)