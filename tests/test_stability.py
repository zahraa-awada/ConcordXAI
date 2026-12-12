"""
Tests use hand-made explanations so they run instantly and the expected answer is known.
The metric is a simple Spearman correlation, standing in for the agreement metrics.
"""

import numpy as np
import pytest
from scipy.stats import spearmanr

from concordxai.core.explanation import Explanation
from concordxai.core.stability import (
    Summary,
    compare,
    cross_agreement,
    min_effect_for,
    noise_baseline,
    permutation_test,
    run_seeds,
    self_agreement,
)

FEATURES = ["f0", "f1", "f2", "f3", "f4"]


def spearman(a, b):
    return spearmanr(a, b).statistic


# Builds a fake local explanation: a fixed pattern plus a little seed-dependent noise.
def fake_run(method, pattern, seed, noise=0.05, rows=4):
    rng = np.random.default_rng(seed)
    values = np.tile(pattern, (rows, 1)) + rng.normal(scale=noise, size=(rows, len(pattern)))
    return Explanation(method=method, values=values, feature_names=FEATURES, signed=True, seed=seed)


# Two methods with opposite rankings of the features.
PATTERN_A = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
PATTERN_B = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


# run_seeds calls the explainer once per seed and passes the other arguments through.
def test_run_seeds_calls_once_per_seed():
    calls = []

    def explain(seed, pattern):
        calls.append(seed)
        return fake_run("m", pattern, seed)

    runs = run_seeds(explain, [3, 4, 5], pattern=PATTERN_A)
    assert calls == [3, 4, 5]
    assert [r.seed for r in runs] == [3, 4, 5]


# One seed is not enough, and repeated seeds would fake perfect agreement.
@pytest.mark.parametrize("seeds", [[0], [1, 1, 2]])
def test_run_seeds_rejects_bad_seeds(seeds):
    with pytest.raises(ValueError):
        run_seeds(lambda seed: None, seeds)


# An explanation compared with itself agrees perfectly, at both levels.
def test_compare_identical_is_perfect():
    a = fake_run("m", PATTERN_A, seed=0)
    assert compare(a, a, spearman, "global") == pytest.approx(1.0)
    assert compare(a, a, spearman, "local") == pytest.approx(1.0)


# Local comparison is impossible with a global explanation (permutation importance).
def test_compare_local_rejects_global_explanation():
    a = fake_run("shap", PATTERN_A, seed=0)
    pi = Explanation(method="permutation", values=PATTERN_A, feature_names=FEATURES, signed=False)
    assert compare(a, pi, spearman, "global") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compare(a, pi, spearman, "local")


# Different features or a wrong level name are rejected.
def test_compare_rejects_bad_inputs():
    a = fake_run("m", PATTERN_A, seed=0)
    b = Explanation(method="m", values=a.values, feature_names=list("abcde"), signed=True)
    with pytest.raises(ValueError):
        compare(a, b, spearman)
    with pytest.raises(ValueError):
        compare(a, a, spearman, level="both")


# 4 runs give 4*3/2 = 6 self pairs, and 4 x 3 runs give 12 cross pairs.
def test_number_of_pairs():
    runs_a = [fake_run("a", PATTERN_A, s) for s in range(4)]
    runs_b = [fake_run("b", PATTERN_B, s) for s in range(10, 13)]
    assert len(self_agreement(runs_a, spearman)) == 6
    assert len(cross_agreement(runs_a, runs_b, spearman)) == 12


# Self-agreement only makes sense for runs of one method.
def test_self_agreement_rejects_mixed_methods():
    with pytest.raises(ValueError):
        self_agreement([fake_run("a", PATTERN_A, 0), fake_run("b", PATTERN_A, 1)], spearman)


def test_summary_values():
    s = Summary.of(np.array([0.5, 1.0]))
    assert (s.mean, s.min, s.max, s.n) == (0.75, 0.5, 1.0, 2)
    assert s.std == pytest.approx(0.25)


# Two methods with opposite rankings disagree far more than seed noise can explain.
def test_real_disagreement_is_beyond_noise():
    runs_a = [fake_run("a", PATTERN_A, s) for s in range(5)]
    runs_b = [fake_run("b", PATTERN_B, s) for s in range(10, 15)]
    result = noise_baseline(runs_a, runs_b, spearman, level="local")
    assert (result.method_a, result.method_b) == ("a", "b")
    assert result.self_a.mean > 0.9 and result.self_b.mean > 0.9
    assert result.cross.mean < 0
    assert result.beyond_noise and result.meaningful
    assert result.verdict == "Beyond noise"
    assert result.p_value <= 2 / 252  # the real split (or its mirror) is the most extreme of C(10, 5) splits
    assert result.effect > 1


# Two methods with the same pattern only differ by noise, so the difference is not flagged.
def test_noise_only_is_not_flagged():
    runs_a = [fake_run("a", PATTERN_A, s, noise=0.8) for s in range(5)]
    runs_b = [fake_run("b", PATTERN_A, s, noise=0.8) for s in range(10, 15)]
    result = noise_baseline(runs_a, runs_b, spearman, level="local")
    assert not result.beyond_noise


# Very stable methods with a small but systematic difference: beyond noise, but below the minimum effect.
def test_small_difference_is_beyond_noise_but_small():
    shifted = PATTERN_A.copy()
    shifted[[-1, -2]] = shifted[[-2, -1]]  # swap the two least important features
    runs_a = [fake_run("a", PATTERN_A, s, noise=0.0) for s in range(5)]
    runs_b = [fake_run("b", shifted, s, noise=0.0) for s in range(10, 15)]
    result = noise_baseline(runs_a, runs_b, spearman, level="local", min_effect=0.2)
    assert result.effect == pytest.approx(0.1)  # rank correlation 0.9 between methods, 1.0 within each
    assert result.beyond_noise and not result.meaningful
    assert result.verdict == "Beyond noise, small"
    assert result.threshold == pytest.approx(1.0 - 0.2)


# With 2 runs per method the smallest possible p-value is 1/6, so the test can never reach 0.05.
def test_too_few_seeds():
    runs_a = [fake_run("a", PATTERN_A, s) for s in range(2)]
    runs_b = [fake_run("b", PATTERN_B, s) for s in range(10, 12)]
    result = noise_baseline(runs_a, runs_b, spearman, level="local")
    assert result.min_p == pytest.approx(1 / 6)
    assert not result.testable and not result.beyond_noise
    assert result.verdict == "Too few seeds"


@pytest.mark.parametrize("name, k, expected", [
    ("rank_correlation", 5, 0.1), ("pairwise_rank_agreement", 5, 0.1),
    ("feature_agreement", 5, 0.2), ("rank_agreement", 20, 0.1), ("sign_agreement", 2, 0.5),
])
def test_min_effect_for(name, k, expected):
    assert min_effect_for(name, k) == pytest.approx(expected)


# Many runs: a random sample of splits is used, and the real split is always one of them.
def test_permutation_test_with_many_runs():
    runs_a = [fake_run("a", PATTERN_A, s) for s in range(8)]
    runs_b = [fake_run("b", PATTERN_B, s) for s in range(10, 18)]  # C(16, 8) = 12,870 splits > 2,000
    p_value, min_p = permutation_test(runs_a, runs_b, spearman, level="local", max_splits=500)
    assert min_p == pytest.approx(1 / 500)
    assert p_value == pytest.approx(1 / 500)