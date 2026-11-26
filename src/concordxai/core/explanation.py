"""The common result object returned by every explainer.
This is the shared contract between the core, the GUI, the CLI and the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Explanation:
    """Feature attributions produced by one explanation method in one run.

    Attributes:
        method: Name of the method, "shap", "lime" or "permutation".
        values: Local attributions with shape (n_instances, n_features), or
            global importances with shape (n_features,).
        feature_names: One name per feature, in column order.
        signed: True if values carry a direction (SHAP, LIME); False for
            permutation importance.
        seed: Random seed used for this run, or None if the method is deterministic.
        settings: Method settings used (e.g. number of LIME samples), stored for
            the report and the exported script.
    """

    method: str
    values: np.ndarray
    feature_names: list[str]
    signed: bool
    seed: int | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim not in (1, 2):
            raise ValueError("values must be 1-D (global) or 2-D (local)")
        if self.values.shape[-1] != len(self.feature_names):
            raise ValueError("values and feature_names have different numbers of features")

    @property
    def is_local(self) -> bool:
        """True if the explanation holds one row of attributions per instance."""
        return self.values.ndim == 2

    def global_importance(self) -> np.ndarray:
        """Global importance per feature: mean absolute attribution over instances."""
        if self.is_local:
            return np.abs(self.values).mean(axis=0)
        return np.abs(self.values)
