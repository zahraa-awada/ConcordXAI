"""Exporting analysis results to files the user can keep, open in Excel, or attach to a paper.

    explanations   -> CSV, one row per explained person (local) or one row per run (global)
    global ranking -> CSV, one row per run, one column per feature
    agreement      -> CSV, one row per pair of methods, one column per agreement metric
    stability      -> CSV, one row per pair of methods compared against their seed noise
    metadata       -> JSON, settings, package versions and fingerprints (hashes) of the input
                      files, so anyone can check they rerun the analysis on the same files
    figures        -> PNG, PDF or SVG, any figure made by core.plots

The *_table functions build a pandas DataFrame (the GUI can show it directly);
the export_* functions write it to a file and return the path.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from concordxai.core.agreement import (
    feature_agreement,
    pairwise_rank_agreement,
    rank_agreement,
    rank_correlation,
    sign_agreement,
    signed_rank_agreement,
)
from concordxai.core.explanation import Explanation
from concordxai.core.stability import NoiseComparison, compare

# The six agreement metrics of Krishna et al. The first four only look at the top-k features.
TOP_K_METRICS = {
    "feature_agreement": feature_agreement,
    "rank_agreement": rank_agreement,
    "sign_agreement": sign_agreement,
    "signed_rank_agreement": signed_rank_agreement,
}
ALL_FEATURE_METRICS = {
    "rank_correlation": rank_correlation,
    "pairwise_rank_agreement": pairwise_rank_agreement,
}
# Metrics that compare signs (+/-). Global importance is always positive, so at the global level they would
# only repeat feature_agreement and rank_agreement; they are used at the local level only.
SIGN_METRICS = {"sign_agreement", "signed_rank_agreement"}

# Names shown to the user for each metric (GUI, PDF report).
METRIC_NAMES = {
    "feature_agreement": "Feature agreement",
    "rank_agreement": "Rank agreement",
    "sign_agreement": "Sign agreement",
    "signed_rank_agreement": "Signed rank agreement",
    "rank_correlation": "Rank correlation",
    "pairwise_rank_agreement": "Pairwise rank agreement",
}


# Names of the metrics that make sense at a level: all six for local, the four without signs for global.
def metrics_for(level: str) -> list[str]:
    names = list(TOP_K_METRICS) + list(ALL_FEATURE_METRICS)
    return names if level == "local" else [m for m in names if m not in SIGN_METRICS]


# The metric as a function of two value vectors (top-k metrics get their k).
def metric_function(name: str, k: int):
    if name in TOP_K_METRICS:
        return partial(TOP_K_METRICS[name], k=k)
    return ALL_FEATURE_METRICS[name]


# "Feature agreement (k = 5)", "Rank correlation".
def metric_label(name: str, k: int) -> str:
    return f"{METRIC_NAMES[name]} (k = {k})" if name in TOP_K_METRICS else METRIC_NAMES[name]

# Packages whose versions change the results, recorded in the metadata.
PACKAGES = ["concordxai", "numpy", "pandas", "scipy", "scikit-learn", "shap", "lime"]


# Creates the folder of the file if needed and returns the path as a Path.
def _prepare_path(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# One explanation as a table: a column for the method, the seed, the row number, then one column per feature.
# Local (SHAP, LIME): one row per explained person. Global (permutation): a single row with row = None.
def explanation_table(exp: Explanation) -> pd.DataFrame:
    values = exp.values if exp.is_local else exp.values.reshape(1, -1)
    table = pd.DataFrame(values, columns=exp.feature_names)
    table.insert(0, "row", range(len(table)) if exp.is_local else None)
    table.insert(0, "seed", exp.seed)
    table.insert(0, "method", exp.method)
    return table


# All explanations in one table, one under the other. All must have the same features.
def explanations_table(explanations: Sequence[Explanation]) -> pd.DataFrame:
    if not explanations:
        raise ValueError("No explanations to export.")
    if len({tuple(e.feature_names) for e in explanations}) != 1:
        raise ValueError("All explanations must have the same features.")
    return pd.concat([explanation_table(e) for e in explanations], ignore_index=True)


# Overall importance of each feature, one row per run (mean |value| over people for SHAP and LIME).
def global_importance_table(explanations: Sequence[Explanation]) -> pd.DataFrame:
    if not explanations:
        raise ValueError("No explanations to export.")
    if len({tuple(e.feature_names) for e in explanations}) != 1:
        raise ValueError("All explanations must have the same features.")
    table = pd.DataFrame([e.global_importance() for e in explanations], columns=explanations[0].feature_names)
    table.insert(0, "seed", [e.seed for e in explanations])
    table.insert(0, "method", [e.method for e in explanations])
    return table


# The main results table of the GUI: one row per feature, each method's mean global
# importance over its runs (in the method's own unit) and its rank (1 = most important).
# Sorted by the average rank, so features the methods agree are important come first.
def results_table(runs_by_method: Mapping[str, Sequence[Explanation]]) -> pd.DataFrame:
    if not runs_by_method or any(len(runs) == 0 for runs in runs_by_method.values()):
        raise ValueError("Every method needs at least one run.")
    all_runs = [run for runs in runs_by_method.values() for run in runs]
    if len({tuple(e.feature_names) for e in all_runs}) != 1:
        raise ValueError("All explanations must have the same features.")

    table = pd.DataFrame({"feature": all_runs[0].feature_names})
    for method, runs in runs_by_method.items():
        values = np.mean([e.global_importance() for e in runs], axis=0)
        table[method] = values
        table[f"{method}_rank"] = pd.Series(values).rank(ascending=False, method="min").astype(int)
    table["mean_rank"] = table[[f"{m}_rank" for m in runs_by_method]].mean(axis=1)
    return table.sort_values("mean_rank", kind="stable").reset_index(drop=True)


# Correlated feature pairs as a table.
def correlated_pairs_table(pairs: Sequence[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(list(pairs), columns=["feature_a", "feature_b", "correlation"])


# Model performance as a two-column table.
def performance_table(performance: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"measure": list(performance), "value": list(performance.values())})


# Stability results as a table, one row per pair of methods.
# NoiseComparison does not store which metric and level were used, so they are passed as labels.
def stability_table(results: Sequence[NoiseComparison], metric: str = "", level: str = "") -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "metric": metric,
            "level": level,
            "method_a": r.method_a,
            "method_b": r.method_b,
            "self_a_mean": r.self_a.mean,
            "self_a_std": r.self_a.std,
            "self_b_mean": r.self_b.mean,
            "self_b_std": r.self_b.std,
            "cross_mean": r.cross.mean,
            "cross_std": r.cross.std,
            "cross_min": r.cross.min,
            "cross_max": r.cross.max,
            "self_mean": r.self_mean,
            "effect": r.effect,
            "min_effect": r.min_effect,
            "threshold": r.threshold,
            "p_value": r.p_value,
            "beyond_noise": r.beyond_noise,
            "meaningful": r.meaningful,
            "verdict": r.verdict,
        })
    return pd.DataFrame(rows)


# Agreement between methods: one row per pair of methods, one column per metric.
# Takes one explanation per method (e.g. the seed-0 run of SHAP, LIME and permutation).
# level="global" -> compares the overall rankings, works for every pair. The sign metrics are left out.
# level="local"  -> compares person by person; pairs with permutation (no per-person values) are skipped.
def agreement_table(explanations: Sequence[Explanation], k: int = 5, level: str = "global") -> pd.DataFrame:
    methods = [e.method for e in explanations]
    if len(explanations) < 2:
        raise ValueError("At least 2 explanations are needed to measure agreement.")
    if len(set(methods)) != len(methods):
        raise ValueError(f"Give one explanation per method, got {methods}.")

    rows = []
    for a, b in combinations(explanations, 2):
        if level == "local" and not (a.is_local and b.is_local):
            continue
        row = {"method_a": a.method, "method_b": b.method, "level": level, "k": k}
        for name in metrics_for(level):
            row[name] = compare(a, b, metric_function(name, k), level)
        rows.append(row)

    if not rows:
        raise ValueError("No pair of methods can be compared at this level.")
    return pd.DataFrame(rows)


# Writes any table to a CSV file.
def export_table(table: pd.DataFrame, path: str | Path) -> Path:
    path = _prepare_path(path)
    table.to_csv(path, index=False)
    return path


FIGURE_FORMATS = {".png", ".pdf", ".svg"}


# Saves any figure from core.plots. The format comes from the extension: .png, .pdf or .svg.
# dpi only matters for PNG (PDF and SVG are vector files and stay sharp at any size).
def export_figure(fig: Figure, path: str | Path, dpi: int = 300) -> Path:
    if Path(path).suffix.lower() not in FIGURE_FORMATS:
        raise ValueError(f"Figures can be saved as {sorted(FIGURE_FORMATS)}, got '{Path(path).suffix}'.")
    path = _prepare_path(path)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def export_explanations(explanations: Sequence[Explanation], path: str | Path) -> Path:
    return export_table(explanations_table(explanations), path)


def export_global_importance(explanations: Sequence[Explanation], path: str | Path) -> Path:
    return export_table(global_importance_table(explanations), path)


def export_agreement(explanations: Sequence[Explanation], path: str | Path, k: int = 5, level: str = "global") -> Path:
    return export_table(agreement_table(explanations, k, level), path)


def export_stability(results: Sequence[NoiseComparison], path: str | Path, metric: str = "", level: str = "") -> Path:
    return export_table(stability_table(results, metric, level), path)


# SHA-256 fingerprint of a file: two files with the same hash have exactly the same content.
def file_hash(path: str | Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):  # read 1 MB at a time, models can be big
            sha.update(block)
    return sha.hexdigest()


# Python version, operating system and the versions of the packages that affect the results.
def environment_info() -> dict[str, Any]:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None  # not installed
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


# Turns the values json cannot write by itself (numpy numbers and arrays, paths, dataclasses) into plain ones.
def _to_json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):  # numpy numbers and booleans
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Cannot write {type(value).__name__} to JSON.")


# Everything needed to reproduce the analysis: date, settings, versions, and fingerprints of the input files.
# input_files: e.g. {"model": "model.joblib", "test_data": "test.csv"}
def metadata(settings: dict[str, Any], input_files: dict[str, str | Path] | None = None) -> dict[str, Any]:
    files = {
        name: {"path": str(path), "name": Path(path).name, "sha256": file_hash(path)}
        for name, path in (input_files or {}).items()
    }
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "settings": settings,
        "input_files": files,
    }


# Writes any dictionary to a readable JSON file.
def export_json(data: dict[str, Any], path: str | Path) -> Path:
    path = _prepare_path(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_to_json)
    return path


def export_metadata(
    path: str | Path, settings: dict[str, Any], input_files: dict[str, str | Path] | None = None
) -> Path:
    return export_json(metadata(settings, input_files), path)