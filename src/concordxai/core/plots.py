"""Plots of the results. Every function returns a Matplotlib Figure.

The same functions are used by the GUI, the report, and the tests.

Inputs are lists of Explanation objects. 
A list holds the runs of ONE method (one per seed).
When there are several runs, their values are averaged.

    Results of each method   -> plot_importance, plot_shap_beeswarm, plot_local_row
    Comparing methods        -> plot_importance_comparison, plot_rank_dots, plot_rank_heatmap,  plot_local_comparison
    Agreement                -> plot_agreement_heatmap, plot_noise_baseline, plot_local_agreement
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy.stats import rankdata

from concordxai.core.explanation import Explanation
from concordxai.core.stability import MIN_EFFECT, cross_agreement, noise_baseline, self_agreement

Runs = Sequence[Explanation]
Metric = Callable[[np.ndarray, np.ndarray], float]

COLORS = {"shap": "#0072B2", "lime": "#E69F00", "permutation": "#009E73"}
NAMES = {"shap": "SHAP", "lime": "LIME", "permutation": "Permutation"}
POSITIVE, NEGATIVE = "#D55E00", "#0072B2"  # bars pushing towards/away from the explained class
UNITS = {
    "shap": "Mean |SHAP value|",
    "lime": "Mean |LIME weight|",
    "permutation": "Drop in score when shuffled",
}


# ---helpers ---

def _name(method: str) -> str:
    return NAMES.get(method, method)


def _color(method: str) -> str:
    return COLORS.get(method, "0.4")


# Checks the runs are not empty, come from one method and have the same features. Returns the method name.
def _check_runs(runs: Runs) -> str:
    if not runs:
        raise ValueError("No explanations to plot.")
    if len({r.method for r in runs}) != 1:
        raise ValueError("All runs must come from the same method.")
    if len({tuple(r.feature_names) for r in runs}) != 1:
        raise ValueError("All runs must have the same features.")
    return runs[0].method


# Mean global importance over the runs, and its standard deviation (variation across seeds).
def _global(runs: Runs) -> tuple[np.ndarray, np.ndarray]:
    values = np.array([r.global_importance() for r in runs])
    return values.mean(axis=0), values.std(axis=0)


# Mean local values over the runs (one row per explained instance).
def _local(runs: Runs) -> np.ndarray:
    if not all(r.is_local for r in runs):
        raise ValueError("This plot needs local explanations (SHAP or LIME).")
    if len({r.values.shape for r in runs}) != 1:
        raise ValueError("All runs must explain the same rows.")
    return np.mean([r.values for r in runs], axis=0)


# Positions of the `top` largest values, largest first.
def _top(values: np.ndarray, top: int) -> np.ndarray:
    return np.argsort(-np.abs(values), kind="stable")[:top]


# Rank of every feature, 1 = most important. Tied features share the best of their ranks,
# e.g. importances [0.5, 0, 0, 0] give ranks [1, 2, 2, 2], not an arbitrary 2, 3, 4.
def _ranks(values: np.ndarray) -> np.ndarray:
    return rankdata(-np.asarray(values), method="min").astype(int)


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


# Checks that each method has runs and that all methods share the same features.
def _check_methods(runs_by_method: Mapping[str, Runs], minimum: int = 2) -> list[str]:
    if len(runs_by_method) < minimum:
        raise ValueError(f"At least {minimum} methods are needed.")
    features = set()
    for runs in runs_by_method.values():
        _check_runs(runs)
        features.add(tuple(runs[0].feature_names))
    if len(features) != 1:
        raise ValueError("All methods must have the same features.")
    return list(runs_by_method)


# ---- results of each method ----

# Bar chart of one method's global importance (top features).
# With several runs, error bars show how much the value changed across seeds.
def plot_importance(runs: Runs, top: int = 10, show_spread: bool = True) -> Figure:
    method = _check_runs(runs)
    mean, std = _global(runs)
    order = _top(mean, top)
    names = runs[0].feature_names

    fig = Figure(figsize=(7, 0.4 * len(order) + 1.5), layout="constrained")
    ax = fig.subplots()
    xerr = std[order] if show_spread and len(runs) > 1 else None
    ax.barh(range(len(order)), mean[order], xerr=xerr, color=_color(method), capsize=3,
            error_kw={"ecolor": "0.3", "lw": 1})
    ax.set_yticks(range(len(order)), [names[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlabel(UNITS.get(method, "Importance"))
    title = f"{_name(method)}: top {len(order)} features"
    if xerr is not None:
        title += f"\n(error bars: variation across {len(runs)} seeds)"
    ax.set_title(title)
    _clean(ax)
    return fig


# SHAP summary (beeswarm) plot: one dot per explained row and feature.
# Left/right = SHAP value, colour = the feature's value in that row (blue is low, red is high).
def plot_shap_beeswarm(runs: Runs, X_explain: pd.DataFrame, top: int = 10, seed: int = 0) -> Figure:
    method = _check_runs(runs)
    if method != "shap":
        raise ValueError("The beeswarm plot is for SHAP explanations.")
    values = _local(runs)
    if len(X_explain) != len(values):
        raise ValueError("X_explain must contain the explained rows, in the same order.")
    order = _top(np.abs(values).mean(axis=0), top)
    names = runs[0].feature_names
    rng = np.random.default_rng(seed)  # small vertical jitter so dots do not hide each other

    fig = Figure(figsize=(8, 0.45 * len(order) + 1.5), layout="constrained")
    ax = fig.subplots()
    points = None
    for i, j in enumerate(order):
        x = X_explain.iloc[:, j].to_numpy(dtype=float)
        spread = np.ptp(x)
        colour = (x - x.min()) / spread if spread > 0 else np.full(len(x), 0.5)
        points = ax.scatter(values[:, j], i + rng.uniform(-0.2, 0.2, len(x)), c=colour,
                            cmap="coolwarm", vmin=0, vmax=1, s=18, edgecolor="none")
    ax.axvline(0, color="0.5", lw=0.8)
    ax.set_yticks(range(len(order)), [names[j] for j in order])
    ax.invert_yaxis()
    ax.set_xlabel("SHAP value (+ pushes towards the explained class)")
    bar = fig.colorbar(points, ax=ax, ticks=[0, 1], shrink=0.7)
    bar.ax.set_yticklabels(["Low", "High"])
    bar.set_label("Feature value")
    ax.set_title("SHAP summary: one dot per explained row")
    _clean(ax)
    return fig


# One explained row, one method (SHAP or LIME): which features pushed the prediction up or down.
# If X_explain is given, the labels show the feature values of that row.
def plot_local_row(runs: Runs, row: int, X_explain: pd.DataFrame | None = None, top: int = 10) -> Figure:
    method = _check_runs(runs)
    values = _local(runs)
    if not 0 <= row < len(values):
        raise IndexError(f"Row must be between 0 and {len(values) - 1}.")
    v = values[row]
    order = _top(v, top)
    names = runs[0].feature_names
    if X_explain is not None:
        labels = [f"{names[j]} = {X_explain.iloc[row, j]:.3g}" for j in order]
    else:
        labels = [names[j] for j in order]

    fig = Figure(figsize=(7, 0.4 * len(order) + 1.5), layout="constrained")
    ax = fig.subplots()
    ax.barh(range(len(order)), v[order], color=[POSITIVE if x > 0 else NEGATIVE for x in v[order]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(order)), labels)
    ax.invert_yaxis()
    ax.set_xlabel(f"{_name(method)} value (orange = towards the explained class, blue = away)")
    ax.set_title(f"{_name(method)} explanation of row {row}")
    _clean(ax)
    return fig


# ---- comparing methods ----

# Global importance of all methods side by side. Each method is scaled so its largest value is 1, because the methods use different units.
def plot_importance_comparison(runs_by_method: Mapping[str, Runs], top: int = 12) -> Figure:
    methods = _check_methods(runs_by_method)
    scaled = {}
    for m in methods:
        mean, _ = _global(runs_by_method[m])
        scaled[m] = mean / mean.max() if mean.max() > 0 else mean
    order = _top(np.mean([scaled[m] for m in methods], axis=0), top)
    names = runs_by_method[methods[0]][0].feature_names

    fig = Figure(figsize=(7.5, 0.5 * len(order) + 1.5), layout="constrained")
    ax = fig.subplots()
    height = 0.8 / len(methods)
    for i, m in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2) * height
        ax.barh(np.arange(len(order)) + offset, scaled[m][order], height, color=_color(m), label=_name(m))
    ax.set_yticks(range(len(order)), [names[j] for j in order])
    ax.invert_yaxis()
    ax.set_xlabel("Importance (scaled so each method's largest value is 1)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Global importance by method")
    _clean(ax)
    return fig


# Rank of each feature for every method, one row per feature. A long grey line means the methods disagree.
def plot_rank_dots(runs_by_method: Mapping[str, Runs], top: int = 12) -> Figure:
    methods = _check_methods(runs_by_method)
    means = {m: _global(runs_by_method[m])[0] for m in methods}
    ranks = {m: _ranks(means[m]) for m in methods}
    order = np.argsort(np.mean([ranks[m] for m in methods], axis=0), kind="stable")[:top]
    names = runs_by_method[methods[0]][0].feature_names

    fig = Figure(figsize=(7.5, 0.45 * len(order) + 1.8), layout="constrained")
    ax = fig.subplots()
    for i, j in enumerate(order):
        r = [ranks[m][j] for m in methods]
        ax.plot([min(r), max(r)], [i, i], color="0.8", lw=2, zorder=1)
    for m in methods:
        ax.scatter([ranks[m][j] for j in order], range(len(order)), color=_color(m), s=45,
                   label=_name(m), zorder=2)
    ax.set_yticks(range(len(order)), [names[j] for j in order])
    ax.invert_yaxis()
    ax.set_xlabel("Rank (1 = most important)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))  # outside, so it never hides a dot
    ax.set_title("Feature rank by method\n(long grey line = the methods disagree)")
    _clean(ax)
    return fig


# Table-like heatmap of the rank of each feature for every method
def plot_rank_heatmap(runs_by_method: Mapping[str, Runs], top: int = 12) -> Figure:
    methods = _check_methods(runs_by_method)
    ranks = {m: _ranks(_global(runs_by_method[m])[0]) for m in methods}
    order = np.argsort(np.mean([ranks[m] for m in methods], axis=0), kind="stable")[:top]
    names = runs_by_method[methods[0]][0].feature_names
    n_features = len(names)
    table = np.array([[ranks[m][j] for m in methods] for j in order])

    fig = Figure(figsize=(1.4 * len(methods) + 3, 0.4 * len(order) + 1.5), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(table, cmap="Blues_r", vmin=1, vmax=n_features, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            dark = table[i, j] <= n_features / 3
            ax.text(j, i, table[i, j], ha="center", va="center", color="white" if dark else "black")
    ax.set_xticks(range(len(methods)), [_name(m) for m in methods])
    ax.set_yticks(range(len(order)), [names[j] for j in order])
    fig.colorbar(image, ax=ax, label="Rank (1 = most important)", shrink=0.7)
    ax.set_title("Feature rank by method")
    return fig


# One explained row: SHAP and LIME side by side, each scaled so its largest absolute value is 1.
def plot_local_comparison(runs_a: Runs, runs_b: Runs, row: int, top: int = 10) -> Figure:
    method_a, method_b = _check_runs(runs_a), _check_runs(runs_b)
    a, b = _local(runs_a), _local(runs_b)
    if a.shape != b.shape:
        raise ValueError("Both methods must explain the same rows.")
    if not 0 <= row < len(a):
        raise IndexError(f"Row must be between 0 and {len(a) - 1}.")
    va, vb = a[row], b[row]
    va = va / np.abs(va).max() if np.abs(va).max() > 0 else va
    vb = vb / np.abs(vb).max() if np.abs(vb).max() > 0 else vb
    order = _top(np.abs(va) + np.abs(vb), top)
    names = runs_a[0].feature_names

    fig = Figure(figsize=(7.5, 0.5 * len(order) + 1.5), layout="constrained")
    ax = fig.subplots()
    y = np.arange(len(order))
    ax.barh(y - 0.2, va[order], 0.4, color=_color(method_a), label=_name(method_a))
    ax.barh(y + 0.2, vb[order], 0.4, color=_color(method_b), label=_name(method_b))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [names[j] for j in order])
    ax.invert_yaxis()
    ax.set_xlabel("Attribution (scaled; + pushes towards the explained class)")
    ax.legend(frameon=False)
    ax.set_title(f"Row {row}: {_name(method_a)} vs {_name(method_b)}")
    _clean(ax)
    return fig


# ---- agreement ----

# Method x method heatmap of one agreement metric, from the table made by io.export.agreement_table.
def plot_agreement_heatmap(table: pd.DataFrame, metric: str) -> Figure:
    if metric not in table.columns:
        raise ValueError(f"'{metric}' is not a column of the agreement table.")
    methods = list(dict.fromkeys(list(table["method_a"]) + list(table["method_b"])))
    matrix = np.eye(len(methods))
    for _, r in table.iterrows():
        i, j = methods.index(r["method_a"]), methods.index(r["method_b"])
        matrix[i, j] = matrix[j, i] = r[metric]
    low = -1 if metric == "rank_correlation" else 0

    fig = Figure(figsize=(4.8, 4), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap="Blues", vmin=low, vmax=1)
    for i in range(len(methods)):
        for j in range(len(methods)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] > 0.6 else "black")
    labels = [_name(m) for m in methods]
    ax.set_xticks(range(len(methods)), labels)
    ax.set_yticks(range(len(methods)), labels)
    fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_title(metric.replace("_", " ").capitalize())
    return fig


# For every pair of methods: each method's agreement with itself across seeds (its noise),
# their agreement with each other, and the threshold (dashed line: mean self-agreement minus min_effect).
# The title gives the verdict of the permutation test and the effect size (see stability.py).
def plot_noise_baseline(
    runs_by_method: Mapping[str, Runs], metric: Metric, metric_name: str, level: str = "global", seed: int = 0,
    min_effect: float = MIN_EFFECT,
) -> Figure:
    methods = _check_methods(runs_by_method)
    if level == "local":
        methods = [m for m in methods if all(r.is_local for r in runs_by_method[m])]
    pairs = list(combinations(methods, 2))
    if not pairs:
        raise ValueError("No pair of methods can be compared at this level.")
    rng = np.random.default_rng(seed) 
    fig = Figure(figsize=(4 * len(pairs), 4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(pairs), sharey=True))
    for ax, (a, b) in zip(axes, pairs):
        runs_a, runs_b = runs_by_method[a], runs_by_method[b]
        result = noise_baseline(runs_a, runs_b, metric, level, min_effect=min_effect)
        groups = [
            self_agreement(runs_a, metric, level),
            self_agreement(runs_b, metric, level),
            cross_agreement(runs_a, runs_b, metric, level),
        ]
        ax.boxplot(groups, widths=0.5, showfliers=False, medianprops={"color": "black"})
        for i, (scores, colour) in enumerate(zip(groups, [_color(a), _color(b), "0.3"])):
            ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(scores)), scores, s=14, color=colour,
                       alpha=0.8, zorder=3)
        ax.axhline(result.threshold, ls="--", color="crimson", lw=1, label=f"Self-agreement − {min_effect:g}")
        ax.set_xticks([1, 2, 3], [f"{_name(a)}\nvs itself", f"{_name(b)}\nvs itself",
                                  f"{_name(a)}\nvs {_name(b)}"], fontsize=8)
        ax.set_title(f"{_name(a)} vs {_name(b)}: {result.verdict.lower()}\n"
                     f"(effect {result.effect:+.2f}, p = {result.p_value:.3f})", fontsize=10)
        _clean(ax)
    axes[0].set_ylabel(metric_name)
    axes[-1].legend(frameon=False, loc="best")
    fig.suptitle(f"Agreement compared with seed noise ({level})")
    return fig


# Distribution of the per-row agreement between two local methods (SHAP vs LIME).
# threshold draws the dashed line from the noise baseline (mean self-agreement minus the minimum effect).
def plot_local_agreement(
    exp_a: Explanation, exp_b: Explanation, metric: Metric, metric_name: str, threshold: float | None = None
) -> Figure:
    if not (exp_a.is_local and exp_b.is_local):
        raise ValueError("Local agreement needs two local explanations (SHAP or LIME).")
    if exp_a.values.shape != exp_b.values.shape:
        raise ValueError("Both explanations must cover the same rows.")
    scores = [metric(ra, rb) for ra, rb in zip(exp_a.values, exp_b.values)]

    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    values, counts = np.unique(np.round(scores, 6), return_counts=True)
    if len(values) <= 11:  # top-k metrics only take a few values (0, 1/k, 2/k, ...): one bar per value
        width = 0.8 * np.min(np.diff(values)) if len(values) > 1 else 0.1
        ax.bar(values, counts, width=width, color="0.6", edgecolor="white")
    else:
        ax.hist(scores, bins=10, range=(min(0.0, min(scores)), 1.0), color="0.6", edgecolor="white")
    if threshold is not None:
        ax.axvline(threshold, ls="--", color="crimson", label="Threshold from the noise baseline")
        ax.legend(frameon=False, loc="upper left")
    ax.set_xlabel(f"{metric_name} between {_name(exp_a.method)} and {_name(exp_b.method)}")
    ax.set_ylabel("Number of explained rows")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # counts are whole numbers
    ax.set_title("Agreement across explained rows")
    _clean(ax)
    return fig