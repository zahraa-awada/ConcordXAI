"""Seed-noise baseline: each method's agreement with itself across random seeds.

LIME and Kernel SHAP use random sampling, so the same method run with two different
seeds gives slightly different explanations. Before calling a difference between two
methods "disagreement", we check how much each method disagrees with itself.

    self-agreement  -> method A (seed 1) vs method A (seed 2), for every pair of seeds
    cross-agreement -> method A (seed i) vs method B (seed j), for every combination
    noise floor     -> the lowest agreement self-agreement normally reaches
                       (mean - 2 * std, for the noisier of the two methods)

If the cross-agreement is below the noise floor, the methods really disagree.
Otherwise the difference can be explained by random sampling alone (Patel, 2026).

"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Callable, Sequence

import numpy as np

from concordxai.core.explanation import Explanation

Metric = Callable[[np.ndarray, np.ndarray], float]
LEVELS = ("global", "local")


# Runs one explainer once per seed and returns the list of explanations.
# Example: run_seeds(explain_lime, [0, 1, 2], model=model, X_train=X, X_explain=X_small)
def run_seeds(explain_fn: Callable[..., Explanation], seeds: Sequence[int], **kwargs) -> list[Explanation]:
    if len(seeds) < 2:
        raise ValueError("At least 2 seeds are needed to measure a method's agreement with itself.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must all be different.")
    return [explain_fn(seed=seed, **kwargs) for seed in seeds]


# Compares two explanations with one metric.
# level="global" -> compares the global importance (mean |value| per feature) of each explanation.
# level="local"  -> compares row by row (the same explained person in both) and averages the scores.
#                   Only possible when both explanations are local (SHAP, LIME) on the same rows.
def compare(a: Explanation, b: Explanation, metric: Metric, level: str = "global") -> float:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got '{level}'.")
    if a.feature_names != b.feature_names:
        raise ValueError("The two explanations must have the same features in the same order.")

    if level == "global":
        return float(metric(a.global_importance(), b.global_importance()))

    if not (a.is_local and b.is_local):
        raise ValueError("Local comparison needs two local explanations (SHAP or LIME, not permutation).")
    if a.values.shape != b.values.shape:
        raise ValueError("Local comparison needs explanations of the same rows.")
    return float(np.mean([metric(row_a, row_b) for row_a, row_b in zip(a.values, b.values)]))


# Agreement of one method with itself: compares every pair of runs (seed 1 vs 2, 1 vs 3, 2 vs 3, ...).
def self_agreement(runs: Sequence[Explanation], metric: Metric, level: str = "global") -> np.ndarray:
    if len(runs) < 2:
        raise ValueError("At least 2 runs are needed.")
    if len({run.method for run in runs}) != 1:
        raise ValueError("All runs must come from the same method.")
    return np.array([compare(a, b, metric, level) for a, b in combinations(runs, 2)])


# Agreement between two methods: compares every run of A with every run of B.
def cross_agreement(
    runs_a: Sequence[Explanation], runs_b: Sequence[Explanation], metric: Metric, level: str = "global"
) -> np.ndarray:
    if not runs_a or not runs_b:
        raise ValueError("Both methods need at least one run.")
    return np.array([compare(a, b, metric, level) for a, b in product(runs_a, runs_b)])


# Mean, spread and range of a set of agreement scores.
@dataclass
class Summary:
    mean: float
    std: float
    min: float
    max: float
    n: int  # number of compared pairs

    @classmethod
    def of(cls, scores: np.ndarray) -> "Summary":
        scores = np.asarray(scores, dtype=float)
        return cls(
            mean=float(scores.mean()),
            std=float(scores.std()),
            min=float(scores.min()),
            max=float(scores.max()),
            n=len(scores),
        )

    # Lowest agreement the method normally reaches with itself (mean minus two standard deviations).
    @property
    def lower_bound(self) -> float:
        return self.mean - 2 * self.std


# Result of comparing two methods against their own seed noise.
@dataclass
class NoiseComparison:
    method_a: str
    method_b: str
    self_a: Summary   # method A vs itself
    self_b: Summary   # method B vs itself
    cross: Summary    # method A vs method B
    noise_floor: float  # lower bound of the noisier method

    # True if A and B agree less than random seed noise can explain.
    @property
    def beyond_noise(self) -> bool:
        return self.cross.mean < self.noise_floor

    # How far the cross-agreement falls below the noise floor (positive = real disagreement).
    @property
    def gap(self) -> float:
        return self.noise_floor - self.cross.mean


# The main function: compares the agreement between two methods with each method's agreement with itself.
def noise_baseline(
    runs_a: Sequence[Explanation], runs_b: Sequence[Explanation], metric: Metric, level: str = "global"
) -> NoiseComparison:
    self_a = Summary.of(self_agreement(runs_a, metric, level))
    self_b = Summary.of(self_agreement(runs_b, metric, level))
    cross = Summary.of(cross_agreement(runs_a, runs_b, metric, level))
    return NoiseComparison(
        method_a=runs_a[0].method,
        method_b=runs_b[0].method,
        self_a=self_a,
        self_b=self_b,
        cross=cross,
        noise_floor=min(self_a.lower_bound, self_b.lower_bound),
    )
