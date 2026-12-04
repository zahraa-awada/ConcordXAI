#diagnostics next to the results linked to disagreement (correlated features/model performance)
#model performance so that agreement is never read as a measure of how good the model is.

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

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

# Accuracy, balanced accuracy, F1 and the majority-class baseline.

def model_performance(model, X: pd.DataFrame, y) -> dict[str, float]:
    y = np.asarray(y)
    y_pred = model.predict(X)
    classes, counts = np.unique(y, return_counts=True)
    # Binary F1 scores the second class (the one explained by default), so text labels work too.
    f1 = (f1_score(y, y_pred, pos_label=classes[1]) if len(classes) == 2
          else f1_score(y, y_pred, average="macro"))
    return {
        #The baseline is the accuracy of always predicting the most common class. A model barely above it has learned little, so its explanations mean little.
        "accuracy": float(accuracy_score(y, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "f1": float(f1),  # binary for 2 classes, macro-averaged otherwise
        "majority_baseline": float(counts.max() / counts.sum()),
    }