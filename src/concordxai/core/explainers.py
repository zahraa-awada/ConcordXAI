"""Wrappers around SHAP, LIME and permutation importance.

Each function takes a fitted scikit-learn classifier and data, and returns an Explanation. 
"""
#to be implemented
from __future__ import annotations

from concordxai.core.explanation import Explanation


def explain_shap(model, X_background, X_explain, seed: int, **settings) -> Explanation:
    """Kernel SHAP attributions for each row of X_explain (signed, local)."""
    raise NotImplementedError


def explain_lime(model, X_train, X_explain, seed: int, **settings) -> Explanation:
    """LIME attributions for each row of X_explain (signed, local).

    Use discretize_continuous=False by default and record it in settings.
    """
    raise NotImplementedError


def explain_permutation(model, X_test, y_test, seed: int, **settings) -> Explanation:
    """Permutation importance on the test set (unsigned, global)."""
    raise NotImplementedError
