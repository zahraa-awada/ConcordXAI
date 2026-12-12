"""The common result object returned by every explainer.
This is the shared contract between the core, the GUI, the CLI and the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Explanation:
    #Feature attributions produced by one explanation method in one run.


    method: str #name of method
    values: np.ndarray #the importance numbers --> local (SHAP/LIME): table with one row per person/one column per feature or global (PI); one number
    feature_names: list[str] #one name per feature
    signed: bool #true if values have direction +/-(SHAP/LIME, false for permutation importance)
    seed: int | None = None #random seed for repropducibilty 
    settings: dict[str, Any] = field(default_factory=dict) #method's e.g. number of samples
    # Rows used for the global importance of a local explanation (a bootstrap sample when the data vary across seeds; may repeat rows). None = all rows.
    global_rows: np.ndarray | None = None

    def __post_init__(self) -> None: #runs automatically 
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim not in (1, 2):
            raise ValueError("values must be 1-D (global) or 2-D (local)")
        if self.values.shape[-1] != len(self.feature_names):
            raise ValueError("values and feature_names have different numbers of features")
        if self.global_rows is not None:
            self.global_rows = np.asarray(self.global_rows, dtype=int)
            if not self.is_local:
                raise ValueError("global_rows only applies to local explanations")
            if self.global_rows.size == 0 or self.global_rows.min() < 0 or self.global_rows.max() >= len(self.values):
                raise ValueError("global_rows must be row positions of values")

    @property
    def is_local(self) -> bool:
        """True if the explanation holds one row of attributions per instance.""" #local or global
        return self.values.ndim == 2

    def global_importance(self) -> np.ndarray: #builds global ranking
        """Global importance per feature: mean absolute attribution over instances.""" #turns table into one ranking (average) to be able to compare SHAP/LIME to PI
        if self.is_local:
            rows = self.values if self.global_rows is None else self.values[self.global_rows]
            return np.abs(rows).mean(axis=0)
        return np.abs(self.values)