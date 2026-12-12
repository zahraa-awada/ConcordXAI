#diagnostics next to the results linked to disagreement (correlated features/model performance)
#model performance so that agreement is never read as a measure of how good the model is.

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

# Below this ROC AUC the model separates the classes poorly (0.5 = chance, 1 = perfect).
WEAK_AUC = 0.7
# Display names of the model_performance measures.
PERFORMANCE_NAMES = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "f1": "F1",
                     "roc_auc": "ROC AUC", "majority_baseline": "Majority baseline"}

#Correlated feature pairs is a known cause of disagreement involving permutation importance
#correlated pairs with their correlation at least a certain threshold
def correlated_pairs(
    X: pd.DataFrame, threshold: float = 0.8, method: str = "pearson"  #X is feature data. correlation  is between 0 and 1 method is linear(pearson) or rank-based (spearman)
) -> list[tuple[str, str, float]]: #tuple (first, second, correlation)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    corr = X.corr(method=method)
    names = list(corr.columns)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = corr.iloc[i, j]
            if not np.isnan(r) and abs(r) >= threshold:
                pairs.append((names[i], names[j], float(r)))
    return sorted(pairs, key=lambda p: abs(p[2]), reverse=True)

# Accuracy, balanced accuracy, F1, ROC AUC and the majority-class baseline.

def model_performance(model, X: pd.DataFrame, y) -> dict[str, float]:
    y = np.asarray(y)
    y_pred = model.predict(X)
    classes, counts = np.unique(y, return_counts=True)
    # Binary F1 scores the second class (the one explained by default), so text labels work too.
    f1 = (f1_score(y, y_pred, pos_label=classes[1]) if len(classes) == 2
          else f1_score(y, y_pred, average="macro"))
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "f1": float(f1),  # binary for 2 classes, macro-averaged otherwise
        "roc_auc": _roc_auc(model, X, y),
        #The accuracy of always predicting the most common class.
        "majority_baseline": float(counts.max() / counts.sum()),
    }


# ROC AUC of the predicted probabilities, which SHAP and LIME explain. Unlike accuracy it does not
# depend on class balance: 0.5 is chance for any dataset. Multiclass: one-vs-rest, macro-averaged.
# NaN when it cannot be computed (no predict_proba, or a class missing from the test data).
def _roc_auc(model, X: pd.DataFrame, y: np.ndarray) -> float:
    if not hasattr(model, "predict_proba"):
        return float("nan")
    model_classes = list(model.classes_)
    if set(model_classes) - set(np.unique(y)):
        return float("nan")
    proba = model.predict_proba(X)
    try:
        if len(model_classes) == 2:
            return float(roc_auc_score(y == model_classes[1], proba[:, 1]))
        return float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=model_classes))
    except ValueError:
        return float("nan")


# Whether the model is too weak for its explanations to say much about the data, with a message
# for the user. Judged on ROC AUC only; None when the AUC could not be computed.
def weak_model(performance: dict[str, float]) -> tuple[bool | None, str]:
    auc = performance.get("roc_auc", float("nan"))
    if np.isnan(auc):
        return None, ("ROC AUC could not be computed (every class the model predicts must appear in the "
                      "test data), so the model's strength was not checked.")
    if auc < WEAK_AUC:
        return True, (f"ROC AUC is {auc:.3f}, below {WEAK_AUC} (0.5 = chance): the model separates the "
                      "classes poorly, so its explanations, agreeing or not, say little about the data.")
    return False, (f"ROC AUC is {auc:.3f} (at least {WEAK_AUC}; 0.5 = chance), so the explanations "
                   "describe a model that learned from its features.")