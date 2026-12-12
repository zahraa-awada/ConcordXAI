"""Seed-noise baseline: is the agreement between two methods lower than each method's agreement with itself?

    self-agreement  -> method A (run 1) vs method A (run 2), for every pair of runs
    cross-agreement -> method A (run i) vs method B (run j), for every combination
    effect          -> self-agreement of the noisier method minus cross-agreement

A permutation test on the pooled runs says whether the effect is beyond seed noise (p <= 0.05), and
min_effect whether it is large enough to matter. Idea of comparing with seed noise: Patel (2026).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import comb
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



ALPHA = 0.05          # significance level of the permutation test
MIN_EFFECT = 0.1      # smallest effect reported as meaningful, on the scale of the metric
MAX_SPLITS = 2_000    # beyond this many possible splits, a random sample of splits is used
TOP_K_METRIC_NAMES = {"feature_agreement", "rank_agreement", "sign_agreement", "signed_rank_agreement"}


# Smallest meaningful effect: 0.1, or one step (1/k) for the top-k metrics.
def min_effect_for(metric_name: str, k: int) -> float:
    if metric_name in TOP_K_METRIC_NAMES:
        return max(MIN_EFFECT, 1 / k)
    return MIN_EFFECT


# Result of comparing two methods against their own seed noise.
@dataclass
class NoiseComparison:
    method_a: str
    method_b: str
    self_a: Summary   # method A vs itself
    self_b: Summary   # method B vs itself
    cross: Summary    # method A vs method B
    p_value: float    # permutation test: share of splits with an effect at least as large
    min_p: float      # smallest p-value the number of runs allows
    min_effect: float = MIN_EFFECT
    alpha: float = ALPHA

    # Mean agreement of the noisier method with itself: the reference for the cross-agreement.
    @property
    def self_mean(self) -> float:
        return min(self.self_a.mean, self.self_b.mean)

    # The method whose self-agreement is the reference.
    @property
    def noisier(self) -> str:
        return self.method_a if self.self_a.mean <= self.self_b.mean else self.method_b

    # How much lower the agreement between the methods is than within the noisier one (positive = disagreement).
    @property
    def effect(self) -> float:
        return self.self_mean - self.cross.mean

    # The cross-agreement must fall below this line for the disagreement to count as meaningful.
    @property
    def threshold(self) -> float:
        return self.self_mean - self.min_effect

    # False when there are too few runs for the test to ever reach alpha (fewer than 3 seeds per method).
    @property
    def testable(self) -> bool:
        return self.min_p <= self.alpha

    # True if A and B agree less than the methods' own randomness can explain.
    @property
    def beyond_noise(self) -> bool:
        return self.testable and self.p_value <= self.alpha

    # Beyond noise and large enough to matter.
    @property
    def meaningful(self) -> bool:
        return self.beyond_noise and self.effect >= self.min_effect

    @property
    def verdict(self) -> str:
        if not self.testable:
            return "Too few seeds"
        if self.meaningful:
            return "Beyond noise"
        if self.beyond_noise:
            return "Beyond noise, small"
        return "Within noise"


# All ways to pick n_a of the pooled runs (or a random sample of them).
def _splits(n_a: int, n_b: int, max_splits: int, seed: int = 0) -> list[tuple[int, ...]]:
    n = n_a + n_b
    if comb(n, n_a) <= max_splits:
        return list(combinations(range(n), n_a))
    rng = np.random.default_rng(seed)
    first = tuple(range(n_a))  # the real split is always included
    return [first] + [tuple(sorted(rng.choice(n, n_a, replace=False))) for _ in range(max_splits - 1)]


# Effect for one split: mean agreement within the reference group minus mean agreement between the groups.
def _effect(scores: np.ndarray, reference: set[int], n: int) -> float:
    within, between = [], []
    for i, j in combinations(range(n), 2):
        if i in reference and j in reference:
            within.append(scores[i, j])
        elif (i in reference) != (j in reference):
            between.append(scores[i, j])
    return float(np.mean(within) - np.mean(between))


# Permutation test on the pooled runs. Returns (p-value, smallest possible p-value).
def permutation_test(runs_a: Sequence[Explanation], runs_b: Sequence[Explanation], metric: Metric,
                     level: str = "global", max_splits: int = MAX_SPLITS) -> tuple[float, float]:
    pooled = list(runs_a) + list(runs_b)
    n = len(pooled)
    scores = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        scores[i, j] = scores[j, i] = compare(pooled[i], pooled[j], metric, level)
    n_a = len(runs_a)
    self_a = np.mean([scores[i, j] for i, j in combinations(range(n_a), 2)])
    self_b = np.mean([scores[i, j] for i, j in combinations(range(n_a, n), 2)])
    # The noisier method is the reference group.
    if self_a <= self_b:
        size, real = n_a, set(range(n_a))
    else:
        size, real = n - n_a, set(range(n_a, n))
    splits = _splits(size, n - size, max_splits)
    if real != set(splits[0]):  # make sure the real split is in the sample
        splits = [tuple(sorted(real))] + [s for s in splits if set(s) != real][: len(splits) - 1]
    observed = _effect(scores, real, n)
    effects = np.array([_effect(scores, set(split), n) for split in splits])
    as_large = int(np.sum(effects >= observed - 1e-12))
    return as_large / len(effects), 1 / len(effects)


# The main function: compares the agreement between two methods with each method's agreement with itself.
def noise_baseline(
    runs_a: Sequence[Explanation], runs_b: Sequence[Explanation], metric: Metric, level: str = "global",
    min_effect: float = MIN_EFFECT, alpha: float = ALPHA,
) -> NoiseComparison:
    self_a = Summary.of(self_agreement(runs_a, metric, level))
    self_b = Summary.of(self_agreement(runs_b, metric, level))
    cross = Summary.of(cross_agreement(runs_a, runs_b, metric, level))
    p_value, min_p = permutation_test(runs_a, runs_b, metric, level)
    return NoiseComparison(
        method_a=runs_a[0].method,
        method_b=runs_b[0].method,
        self_a=self_a,
        self_b=self_b,
        cross=cross,
        p_value=p_value,
        min_p=min_p,
        min_effect=min_effect,
        alpha=alpha,
    )