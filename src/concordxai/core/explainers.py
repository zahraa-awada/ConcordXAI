"""Wrappers around SHAP, LIME and permutation importance.

Each function takes a fitted scikit-learn classifier and pandas DataFrames, and returns an Explanation.
The model must have `predict_proba`.

SHAP and LIME explain the predicted probability of one class. For a binary model the default, 1, is (the positive class).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance

from concordxai.core.explanation import Explanation

#returns probability of class 'class_index' for each row 
def _proba_function(model, feature_names: list[str], class_index: int) -> Callable[[np.ndarray], np.ndarray]:
    def f(X: np.ndarray) -> np.ndarray:
        X_df = pd.DataFrame(np.asarray(X), columns=feature_names) #turning numpy arrays to df to make sure models trained on dfs work without warning
        return model.predict_proba(X_df)[:, class_index]
    return f

#check model and data and return feature names
def _check_inputs(model, *frames: pd.DataFrame) -> list[str]:
    if not hasattr(model, "predict_proba"):
        raise TypeError("The model must have a predict_proba method (a scikit-learn classifier).")
    for X in frames:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Data must be a pandas DataFrame with one column per feature.")
    feature_names = list(frames[0].columns)
    for X in frames[1:]:
        if list(X.columns) != feature_names:
            raise ValueError("All data must have the same columns in the same order.")
    return feature_names

#Kernel SHAP attributions for each row of X_explain (signed and local)
def explain_shap(
    model, #fitted classifier with predict_proba
    X_background: pd.DataFrame, #rows that represent the typical data that SHAP will compare each explained row with (small)
    X_explain: pd.DataFrame, #rows to explain
    seed: int, #random seed
    class_index: int = 1, #column of predict_proba to explain
    nsamples: int | str = "auto", #number of feature combinations SHAP evaluates per row
) -> Explanation:
    
    feature_names = _check_inputs(model, X_background, X_explain)
    f = _proba_function(model, feature_names, class_index)

    np.random.seed(seed)
    explainer = shap.KernelExplainer(f, X_background.to_numpy(), feature_names=feature_names)
    # l1_reg=False keeps every feature. The library default keeps only the top 10
    # and sets the rest to exactly zero, which would create ties in the rankings.
    values = explainer.shap_values(X_explain.to_numpy(), nsamples=nsamples, l1_reg=False, silent=True)

    return Explanation(
        method="shap",
        values=np.asarray(values),
        feature_names=feature_names,
        signed=True,
        seed=seed,
        settings={
            "explainer": "KernelExplainer",
            "class_index": class_index,
            "nsamples": nsamples,
            "l1_reg": False,
            "n_background": len(X_background),
            "n_explained": len(X_explain),
        },
    )

#LIME attributions for each row of X_explain (signed, local)
def explain_lime(
    model,
    X_train: pd.DataFrame, #data used to learn feature means/spreads needed for creating rows
    X_explain: pd.DataFrame,
    seed: int,
    class_index: int = 1,
    num_samples: int = 5000, #number of rows created per explained row
) -> Explanation:

    feature_names = _check_inputs(model, X_train, X_explain)
    n_features = len(feature_names)

    def predict_fn(X: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(X, columns=feature_names))

    # discretize_continuous=False: the library default bins every continuous feature into quartiles, which changes the explanations (Patel, 2026).
    explainer = LimeTabularExplainer(
        training_data=X_train.to_numpy(),
        feature_names=feature_names,
        mode="classification",
        discretize_continuous=False,
        random_state=seed,
    )

    values = np.zeros((len(X_explain), n_features))
    for i, row in enumerate(X_explain.to_numpy()):
        result = explainer.explain_instance(
            row,
            predict_fn,
            labels=(class_index,),
            num_features=n_features,
            num_samples=num_samples,
        )
        # as_map() gives (feature index, weight) pairs for the explained class.
        #put the wieights back in column order to compare between methods consistently
        for feature_index, weight in result.as_map()[class_index]:
            values[i, feature_index] = weight

    return Explanation(
        method="lime",
        values=values,
        feature_names=feature_names,
        signed=True,
        seed=seed,
        settings={
            "class_index": class_index,
            "num_samples": num_samples,
            "discretize_continuous": False,
            "n_train": len(X_train),
            "n_explained": len(X_explain),
        },
    )

#permutation importance on labelled data (unisgned, global)
def explain_permutation(
    model,
    X_test: pd.DataFrame, #labeled data model was not trained on 
    y_test, #true labels for X_test
    seed: int,
    n_repeats: int = 10, #how mamy times each feature is shuffled ->avg result
    scoring: str | None = None, #scikit-learn scoring name 
) -> Explanation:
    """ note: Negative importances (shuffling slightly improved the score, by chance) are set to zero,
    since they mean the feature is not important. 
    The raw values are kept in settings.
    """
    feature_names = _check_inputs(model, X_test)
    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats, random_state=seed, scoring=scoring
    )
    raw: Any = result.importances_mean

    return Explanation(
        method="permutation",
        values=np.clip(raw, 0, None),
        feature_names=feature_names,
        signed=False,
        seed=seed,
        settings={
            "n_repeats": n_repeats,
            "scoring": scoring or "default",
            "raw_importances_mean": [float(v) for v in raw],
            "importances_std": [float(v) for v in result.importances_std],
            "n_samples": len(X_test),
        },
    )