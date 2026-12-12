"""Saving a finished analysis: the PDF report, the CSV tables, the figures and the metadata.

Used by the Export step of the GUI, and usable from Python:

    from concordxai.report import export_all, ExportView
    export_all(analysis, "results/")                                   # analysis = a session.Analysis after run()
    export_all(analysis, "results/", view=ExportView(noise_metric="feature_agreement", noise_level="local"))
    export_all(analysis, "results/", script=True)                      # also analysis.py, to re-run it

The CSV tables hold every metric at every level, so nothing is lost.
The figures and the PDF follow `view`: the metric, level and threshold chosen in the GUI steps
(the GUI passes what it is showing when Export is pressed; the defaults are the GUI's defaults).
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from concordxai import __version__
from concordxai.core.agreement import top_k_is_tied
from concordxai.core.diagnostics import PERFORMANCE_NAMES, correlated_pairs, weak_model
from concordxai.core.explanation import Explanation
from concordxai.core.plots import (
    plot_agreement_heatmap,
    plot_importance,
    plot_local_agreement,
    plot_noise_baseline,
    plot_rank_dots,
    plot_shap_beeswarm,
)
from concordxai.core.stability import NoiseComparison, min_effect_for, noise_baseline
from concordxai.io.export import (
    agreement_table,
    correlated_pairs_table,
    export_agreement,
    export_explanations,
    export_figure,
    export_global_importance,
    export_metadata,
    export_table,
    metric_function,
    metric_label,
    metrics_for,
    performance_table,
    results_table,
    stability_table,
)
from concordxai.script_export import SCRIPT_NAME, export_script

log = logging.getLogger(__name__)

METHOD_NAMES = {"shap": "SHAP", "lime": "LIME", "permutation": "Permutation"}
A4 = (8.27, 11.69)  # inches
TOP = 10  # features shown in the importance plots, as in the Results step


# What the GUI steps are showing; the figures and the PDF follow it. Defaults = the GUI's defaults.
@dataclass
class ExportView:
    agreement_metric: str = "rank_correlation"   # 4 Agreement: the heatmap
    noise_metric: str = "rank_correlation"       # 5 Noise
    noise_level: str = "global"                  # 5 Noise: "global" or "local"
    local_metric: str = "feature_agreement"      # 6 Local: the spread over all rows
    correlation_threshold: float = 0.8           # 7 Diagnostics
    correlation_method: str = "pearson"          # 7 Diagnostics: "pearson" or "spearman"


def _check(analysis, view: ExportView | None = None) -> None:
    if not analysis.has_results:
        raise ValueError("Run the analysis before exporting it.")
    if view is None:
        return
    if view.noise_level not in levels(analysis):
        raise ValueError("The local level needs both SHAP and LIME in the run.")
    if view.agreement_metric not in metrics_for("global") or view.noise_metric not in metrics_for(view.noise_level):
        raise ValueError("This metric cannot be used at this level (sign metrics are local only).")
    if view.local_metric not in metrics_for("local"):
        raise ValueError(f"Unknown metric '{view.local_metric}'.")


def _has_local(analysis) -> bool:
    return {"shap", "lime"} <= set(analysis.runs)


# The levels that can be compared: global always, local only with SHAP and LIME.
def levels(analysis) -> list[str]:
    return ["global", "local"] if _has_local(analysis) else ["global"]


# One global explanation per method: its mean importance over the seeds (as in the GUI).
def mean_global(runs: dict[str, list[Explanation]]) -> list[Explanation]:
    return [Explanation(method=m, values=np.mean([r.global_importance() for r in rs], axis=0),
                        feature_names=rs[0].feature_names, signed=False) for m, rs in runs.items()]


# A warning naming the methods whose global top k was decided by a tie at place k ("" if none).
def tie_note(explanations: list[Explanation], k: int) -> str:
    tied = [METHOD_NAMES[e.method] for e in explanations if top_k_is_tied(e.values, k)]
    if not tied:
        return ""
    return (f"{', '.join(tied)}: several features tie at place {k} (often with importance 0), so "
            f"which of them enter the top {k} follows the column order. The top-k metrics for "
            f"{'this method' if len(tied) == 1 else 'these methods'} partly reflect that choice.")


# One local explanation: its values averaged over the seeds (as in the Local step).
def mean_local(runs: list[Explanation]) -> Explanation:
    return Explanation(method=runs[0].method, values=np.mean([r.values for r in runs], axis=0),
                       feature_names=runs[0].feature_names, signed=True)


# Noise baseline of every pair of methods that can be compared at this level, with one metric.
def noise_results(analysis, metric: str = "rank_correlation", level: str = "global") -> list[NoiseComparison]:
    runs = analysis.runs
    if level == "local":
        runs = {m: r for m, r in runs.items() if m in ("shap", "lime")}
        if len(runs) < 2:
            return []
    k = analysis.settings.k
    f = metric_function(metric, k)
    return [noise_baseline(runs[a], runs[b], f, level, min_effect=min_effect_for(metric, k))
            for a, b in combinations(runs, 2)]


# The noise baseline for every metric at every level, one row per (metric, level, pair).
def noise_table(analysis) -> pd.DataFrame:
    return pd.concat([stability_table(noise_results(analysis, m, level), m, level)
                      for level in levels(analysis) for m in metrics_for(level)], ignore_index=True)


# The Local step for every row: the model's predicted probability and the six metrics, SHAP vs LIME.
def local_rows_table(analysis) -> pd.DataFrame:
    shap, lime = mean_local(analysis.runs["shap"]), mean_local(analysis.runs["lime"])
    k, c = analysis.settings.k, analysis.settings.class_index
    table = pd.DataFrame({"row": range(len(shap.values)),
                          "predicted_probability": analysis.model.predict_proba(analysis.data["X_explain"])[:, c]})
    for name in metrics_for("local"):
        f = metric_function(name, k)
        table[name] = [f(a, b) for a, b in zip(shap.values, lime.values)]
    return table


def _correlated(analysis, view: ExportView) -> list[tuple[str, str, float]]:
    return correlated_pairs(analysis.X, view.correlation_threshold, view.correlation_method)


def _correlation_title(view: ExportView) -> str:
    return f"|r| >= {view.correlation_threshold:g}, {view.correlation_method.capitalize()}"


def settings_dict(analysis, view: ExportView | None = None) -> dict:
    s, view = analysis.settings, view or ExportView()
    return {"methods": list(s.methods), "seeds": s.n_seeds, "background_rows": s.n_background,
            "explained_rows": s.n_explain, "k": s.k, "permutation_repeats": s.n_repeats,
            "class_index": s.class_index, "vary_data": s.vary_data, "target": analysis.target,
            "correlation_threshold": view.correlation_threshold, "correlation_method": view.correlation_method}


def input_files(analysis) -> dict[str, Path]:
    files = {"model": analysis.model_path, "test_data": analysis.test_path}
    if analysis.train_path:
        files["train_data"] = analysis.train_path
    return files


# The figures of the GUI steps, as they are shown, by file name (without extension).
def analysis_figures(analysis, view: ExportView | None = None) -> dict[str, Figure]:
    view = view or ExportView()
    _check(analysis, view)
    runs, k = analysis.runs, analysis.settings.k
    X_explain = analysis.data["X_explain"]

    # 3 Results: a bar chart per method, and the SHAP summary.
    figures = {f"importance_{m}": plot_importance(runs[m], top=TOP) for m in runs}
    if "shap" in runs:
        figures["shap_summary"] = plot_shap_beeswarm(runs["shap"], X_explain, top=TOP)
    # 4 Agreement: the ranks by method, and the heatmap of the chosen metric.
    figures["rank_by_method"] = plot_rank_dots(runs)
    figures[f"agreement_{view.agreement_metric}"] = plot_agreement_heatmap(
        agreement_table(mean_global(runs), k=k), view.agreement_metric)
    # 5 Noise: the chosen metric and level.
    noise_runs = runs if view.noise_level == "global" else {m: runs[m] for m in ("shap", "lime") if m in runs}
    figures[f"noise_baseline_{view.noise_level}_{view.noise_metric}"] = plot_noise_baseline(
        noise_runs, metric_function(view.noise_metric, k), metric_label(view.noise_metric, k), level=view.noise_level,
        min_effect=min_effect_for(view.noise_metric, k))
    # 6 Local: the spread of the chosen metric over all rows, with the threshold from the local noise baseline.
    if _has_local(analysis):
        f = metric_function(view.local_metric, k)
        floor = noise_baseline(runs["shap"], runs["lime"], f, "local",
                               min_effect=min_effect_for(view.local_metric, k)).threshold
        figures[f"local_agreement_{view.local_metric}"] = plot_local_agreement(
            mean_local(runs["shap"]), mean_local(runs["lime"]), f, metric_label(view.local_metric, k), floor)
    return figures


# A page of text (the summary), as a Matplotlib figure so it can go into the same PDF.
def _text_page(title: str, lines: list[str]) -> Figure:
    fig = Figure(figsize=A4)
    fig.text(0.08, 0.95, title, fontsize=18, weight="bold", va="top")
    y = 0.90
    for line in lines:
        if line.startswith("## "):
            y -= 0.012
            fig.text(0.08, y, line[3:], fontsize=12, weight="bold", va="top")
            y -= 0.028
            continue
        for part in textwrap.wrap(line, 95) or [""]:
            fig.text(0.08, y, part, fontsize=9.5, va="top", family="monospace" if line.startswith("  ") else None)
            y -= 0.02
    return fig


# A table on its own page (first `rows` rows). columns: {DataFrame column: header}, in this order.
# The first column (names) gets the most room; numbers are rounded for reading only.
def _table_page(title: str, table: pd.DataFrame, columns: dict[str, str], rows: int = 30,
                decimals: int = 4) -> Figure:
    fig = Figure(figsize=A4)
    fig.text(0.08, 0.95, title, fontsize=14, weight="bold", va="top")
    shown = table[list(columns)].head(rows).copy()
    for c in shown.columns:
        if pd.api.types.is_float_dtype(shown[c]):
            shown[c] = shown[c].map(lambda v: f"{v:.{decimals}f}")
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.85])
    ax.axis("off")
    first = 0.34
    widths = [first] + [(1 - first) / (len(columns) - 1)] * (len(columns) - 1)
    t = ax.table(cellText=shown.values, colLabels=list(columns.values()), colWidths=widths,
                 loc="upper center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.3)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.03
    if len(table) > rows:
        fig.text(0.08, 0.03, f"Showing the first {rows} of {len(table)} rows; the CSV export has all of them.",
                 fontsize=8)
    return fig


def summary_lines(analysis, view: ExportView | None = None) -> list[str]:
    view = view or ExportView()
    s, p = analysis.settings, analysis.performance
    lines = [f"ConcordXAI {__version__}", "", "## Inputs",
             f"Model: {analysis.model_path.name}", f"Test data: {analysis.test_path.name} "
             f"({len(analysis.X)} rows, {len(analysis.feature_names)} features, label '{analysis.target}')"]
    if analysis.train_path:
        lines.append(f"Training data: {analysis.train_path.name}")
    lines += ["", "## Settings",
              f"Methods: {', '.join(METHOD_NAMES[m] for m in s.methods)} · {s.n_seeds} seeds · "
              f"background {s.n_background} rows · {len(analysis.data.get('X_explain', []))} rows explained · "
              f"k = {s.k} · permutation repeats {s.n_repeats} · class {analysis.classes[s.class_index]}",
              "", "## Model performance (test data)"]
    lines += [f"  {PERFORMANCE_NAMES.get(name, name):<20}{value:.3f}" for name, value in p.items()]
    weak, message = weak_model(p)
    lines.append(("Warning: " if weak else "") + message)
    lines += ["", f"## Is the disagreement beyond seed noise? ({view.noise_level}, "
                  f"{metric_label(view.noise_metric, s.k).lower()})"]
    for r in noise_results(analysis, view.noise_metric, view.noise_level):
        lines.append(f"{METHOD_NAMES[r.method_a]} – {METHOD_NAMES[r.method_b]}: {r.verdict.lower()}. Agreement "
                     f"{r.cross.mean:.2f}, self-agreement {r.self_mean:.2f}, effect {r.effect:+.2f} "
                     f"(meaningful from {r.min_effect:g}), p = {r.p_value:.3f}.")
    lines.append("Every metric at every level is in noise_baseline.csv.")
    note = tie_note(mean_global(analysis.runs), s.k)
    if note:
        lines += ["", "## Ties in the top k", note]
    pairs = _correlated(analysis, view)
    lines += ["", f"## Correlated features ({_correlation_title(view)})",
              f"{len(pairs)} pairs" + (" — a likely cause of disagreement for permutation importance."
                                       if pairs else ".")]
    return lines


def write_pdf_report(analysis, path: str | Path, view: ExportView | None = None) -> Path:
    view = view or ExportView()
    _check(analysis, view)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs, k = analysis.runs, analysis.settings.k
    importance = {"feature": "Feature"}
    for m in runs:
        importance[m], importance[f"{m}_rank"] = METHOD_NAMES[m], "Rank"
    agreement = agreement_table(mean_global(runs), k=k)
    agreement["pair"] = [f"{METHOD_NAMES[a]} – {METHOD_NAMES[b]}"
                         for a, b in zip(agreement["method_a"], agreement["method_b"])]
    noise = stability_table(noise_results(analysis, view.noise_metric, view.noise_level))
    noise["pair"] = [f"{METHOD_NAMES[a]} – {METHOD_NAMES[b]}" for a, b in zip(noise["method_a"], noise["method_b"])]
    pages = [_text_page("ConcordXAI report", summary_lines(analysis, view)),
             _table_page("Global importance and rank by method (mean over the seeds)",
                         results_table(runs), importance),
             _table_page("Agreement between methods (global)", agreement,
                         {"pair": "Pair", "feature_agreement": f"Feature agr. (k={k})",
                          "rank_agreement": f"Rank agr. (k={k})", "rank_correlation": "Rank corr.",
                          "pairwise_rank_agreement": "Pairwise rank agr."}, decimals=2),
             _table_page(f"Agreement compared with seed noise ({view.noise_level}, "
                         f"{metric_label(view.noise_metric, k).lower()})", noise,
                         {"pair": "Pair", "self_a_mean": "Self A", "self_b_mean": "Self B", "cross_mean": "Cross",
                          "effect": "Effect", "p_value": "p-value", "verdict": "Verdict"}, decimals=3)]
    pairs = _correlated(analysis, view)
    if pairs:
        pages.append(_table_page(f"Correlated feature pairs ({_correlation_title(view)})",
                                 correlated_pairs_table(pairs),
                                 {"feature_a": "Feature A", "feature_b": "Feature B",
                                  "correlation": "Correlation"}, decimals=3))
    pages += list(analysis_figures(analysis, view).values())
    with PdfPages(path) as pdf:
        for fig in pages:
            pdf.savefig(fig)
    return path


# Writes everything chosen into `folder` and returns the paths written.
# script=True also writes analysis.py, a Python script that reproduces the analysis (script_export.py).
def export_all(analysis, folder: str | Path, pdf: bool = True, tables: bool = True,
               figures: bool = True, meta: bool = True, view: ExportView | None = None,
               script: bool = False) -> list[Path]:
    view = view or ExportView()
    _check(analysis, view)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if pdf:
        written.append(write_pdf_report(analysis, folder / "report.pdf", view))
    if tables:
        runs = analysis.runs
        all_runs = [r for rs in runs.values() for r in rs]
        written += [
            export_explanations(all_runs, folder / "explanations.csv"),
            export_global_importance(all_runs, folder / "global_importance.csv"),
            export_table(results_table(runs), folder / "results.csv"),
            export_agreement(mean_global(runs), folder / "agreement_global.csv", k=analysis.settings.k),
            export_table(noise_table(analysis), folder / "noise_baseline.csv"),
            export_table(correlated_pairs_table(_correlated(analysis, view)), folder / "correlated_pairs.csv"),
            export_table(performance_table(analysis.performance), folder / "performance.csv"),
        ]
        if _has_local(analysis):
            written.append(export_table(local_rows_table(analysis), folder / "agreement_local_rows.csv"))
    if figures:
        for name, fig in analysis_figures(analysis, view).items():
            written.append(export_figure(fig, folder / "figures" / f"{name}.png"))
    if meta:
        written.append(export_metadata(folder / "metadata.json", settings_dict(analysis, view),
                                       input_files(analysis)))
    if script:
        written.append(export_script(analysis, view, folder / SCRIPT_NAME))
    log.info("Exported %d files to %s", len(written), folder)
    return written