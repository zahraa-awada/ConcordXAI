#Each test checks the function returns a Figure (with the expected number of plots) and rejects bad inputs.

from functools import partial

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from concordxai.core.agreement import feature_agreement, rank_correlation
from concordxai.core.explanation import Explanation
from concordxai.core.plots import (
    _ranks,
    plot_agreement_heatmap,
    plot_importance,
    plot_importance_comparison,
    plot_local_agreement,
    plot_local_comparison,
    plot_local_row,
    plot_noise_baseline,
    plot_rank_dots,
    plot_rank_heatmap,
    plot_shap_beeswarm,
)
from concordxai.io.export import agreement_table

FEATURES = ["f0", "f1", "f2", "f3", "f4"]
PATTERN = np.array([5.0, -4.0, 3.0, -2.0, 1.0])


# A fake local explanation (4 rows) made of a fixed pattern plus a little seed noise.
def local_run(method, seed, pattern=PATTERN):
    rng = np.random.default_rng(seed)
    values = np.tile(pattern, (4, 1)) + rng.normal(scale=0.1, size=(4, 5))
    return Explanation(method=method, values=values, feature_names=FEATURES, signed=True, seed=seed)


# A fake permutation explanation (global, non-negative).
def global_run(seed):
    rng = np.random.default_rng(seed)
    values = np.clip(np.abs(PATTERN[::-1]) + rng.normal(scale=0.3, size=5), 0, None)
    return Explanation(method="permutation", values=values, feature_names=FEATURES, signed=False, seed=seed)


@pytest.fixture
def runs():
    return {
        "shap": [local_run("shap", s) for s in range(3)],
        "lime": [local_run("lime", s, PATTERN * 0.5) for s in range(10, 13)],
        "permutation": [global_run(s) for s in range(20, 23)],
    }


@pytest.fixture
def X_explain():
    return pd.DataFrame(np.random.default_rng(0).normal(size=(4, 5)), columns=FEATURES)


# Per-method results: bar chart for every method, including the global one.
@pytest.mark.parametrize("method", ["shap", "lime", "permutation"])
def test_plot_importance(runs, method):
    fig = plot_importance(runs[method], top=3)
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].patches) == 3  # one bar per feature shown


def test_plot_importance_rejects_mixed_methods(runs):
    with pytest.raises(ValueError):
        plot_importance([runs["shap"][0], runs["lime"][0]])


# The beeswarm needs SHAP and the explained rows; LIME is rejected.
def test_plot_shap_beeswarm(runs, X_explain):
    fig = plot_shap_beeswarm(runs["shap"], X_explain)
    assert isinstance(fig, Figure) and len(fig.axes) == 2  # plot + colour bar
    with pytest.raises(ValueError):
        plot_shap_beeswarm(runs["lime"], X_explain)
    with pytest.raises(ValueError):
        plot_shap_beeswarm(runs["shap"], X_explain.iloc[:2])


# One row of one method; a global method or a row that does not exist is rejected.
def test_plot_local_row(runs, X_explain):
    assert isinstance(plot_local_row(runs["lime"], row=1, X_explain=X_explain), Figure)
    with pytest.raises(ValueError):
        plot_local_row(runs["permutation"], row=0)
    with pytest.raises(IndexError):
        plot_local_row(runs["shap"], row=10)


# Comparison plots work with all three methods.
@pytest.mark.parametrize("plot", [plot_importance_comparison, plot_rank_dots, plot_rank_heatmap])
def test_comparison_plots(runs, plot):
    assert isinstance(plot(runs, top=4), Figure)


# One method alone cannot be compared.
def test_comparison_needs_two_methods(runs):
    with pytest.raises(ValueError):
        plot_rank_dots({"shap": runs["shap"]})


def test_plot_local_comparison(runs):
    assert isinstance(plot_local_comparison(runs["shap"], runs["lime"], row=0), Figure)


# The heatmap reads the agreement table made by io.export.
def test_plot_agreement_heatmap(runs):
    table = agreement_table([runs["shap"][0], runs["lime"][0], runs["permutation"][0]], k=3)
    assert isinstance(plot_agreement_heatmap(table, "rank_correlation"), Figure)
    with pytest.raises(ValueError):
        plot_agreement_heatmap(table, "not_a_metric")


# Global level: 3 methods give 3 panels; local level: only SHAP vs LIME (1 panel).
def test_plot_noise_baseline(runs):
    fig = plot_noise_baseline(runs, partial(feature_agreement, k=3), "Feature agreement")
    assert len(fig.axes) == 3
    fig = plot_noise_baseline(runs, rank_correlation, "Rank correlation", level="local")
    assert len(fig.axes) == 1


# Per-row histogram, with and without the noise floor line.
def test_plot_local_agreement(runs):
    metric = partial(feature_agreement, k=3)
    assert isinstance(plot_local_agreement(runs["shap"][0], runs["lime"][0], metric, "FA"), Figure)
    assert isinstance(plot_local_agreement(runs["shap"][0], runs["lime"][0], metric, "FA", noise_floor=0.8), Figure)
    with pytest.raises(ValueError):
        plot_local_agreement(runs["shap"][0], runs["permutation"][0], metric, "FA")


# Edge case: permutation importance can be all zeros after clipping; the plots must not crash.
def test_all_zero_importance(runs):
    zeros = [Explanation(method="permutation", values=np.zeros(5), feature_names=FEATURES, signed=False, seed=0)]
    assert isinstance(plot_importance(zeros), Figure)
    assert isinstance(plot_importance_comparison({"shap": runs["shap"], "permutation": zeros}), Figure)


# Tied features share a rank instead of getting an arbitrary order that depends on the column order.
def test_ranks_share_ties():
    assert list(_ranks(np.array([0.5, 0.0, 0.0, 0.0]))) == [1, 2, 2, 2]
    assert list(_ranks(np.array([0.1, 0.3, 0.3, 0.2]))) == [4, 1, 1, 3]