"""Saving a finished analysis: the PDF report, the CSV tables, the figures and the metadata.

Used by the Export step of the GUI, and usable from Python or the CLI:

    from concordxai.report import export_all
    export_all(analysis, "results/")          # analysis = a session.Analysis after run()

The PDF report has a summary page (inputs, settings, model performance, verdicts), the main
tables, and one page per figure. Everything is built from the same functions as the GUI.
"""

from __future__ import annotations

import textwrap
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from concordxai import __version__
from concordxai.core.agreement import rank_correlation
from concordxai.core.diagnostics import correlated_pairs
from concordxai.core.explanation import Explanation
from concordxai.core.plots import (
    plot_agreement_heatmap,
    plot_importance_comparison,
    plot_local_agreement,
    plot_noise_baseline,
    plot_rank_heatmap,
    plot_shap_beeswarm,
)
from concordxai.core.stability import NoiseComparison, noise_baseline
from concordxai.io.export import (
    agreement_table,
    correlated_pairs_table,
    export_agreement,
    export_explanations,
    export_figure,
    export_global_importance,
    export_metadata,
    export_stability,
    export_table,
    performance_table,
    results_table,
)

METHOD_NAMES = {"shap": "SHAP", "lime": "LIME", "permutation": "Permutation"}
A4 = (8.27, 11.69)  # inches


def _check(analysis) -> None:
    if not analysis.has_results:
        raise ValueError("Run the analysis before exporting it.")


# One global explanation per method: its mean importance over the seeds (as in the GUI).
def mean_global(runs: dict[str, list[Explanation]]) -> list[Explanation]:
    return [Explanation(method=m, values=np.mean([r.global_importance() for r in rs], axis=0),
                        feature_names=rs[0].feature_names, signed=False) for m, rs in runs.items()]


# Noise baseline of every pair of methods, globally, with rank correlation (the report's headline metric).
def noise_results(analysis) -> list[NoiseComparison]:
    runs = analysis.runs
    return [noise_baseline(runs[a], runs[b], rank_correlation, "global") for a, b in combinations(runs, 2)]


def settings_dict(analysis) -> dict:
    s = analysis.settings
    return {"methods": list(s.methods), "seeds": s.n_seeds, "background_rows": s.n_background,
            "explained_rows": s.n_explain, "k": s.k, "permutation_repeats": s.n_repeats,
            "class_index": s.class_index, "target": analysis.target}


def input_files(analysis) -> dict[str, Path]:
    files = {"model": analysis.model_path, "test_data": analysis.test_path}
    if analysis.train_path:
        files["train_data"] = analysis.train_path
    return files


# The figures of the report, by file name (without extension).
def analysis_figures(analysis) -> dict[str, Figure]:
    _check(analysis)
    runs = analysis.runs
    figures = {
        "importance_by_method": plot_importance_comparison(runs),
        "rank_by_method": plot_rank_heatmap(runs),
        "agreement_rank_correlation": plot_agreement_heatmap(
            agreement_table(mean_global(runs), k=analysis.settings.k), "rank_correlation"),
        "noise_baseline": plot_noise_baseline(runs, rank_correlation, "Rank correlation"),
    }
    if "shap" in runs:
        figures["shap_summary"] = plot_shap_beeswarm(runs["shap"], analysis.data["X_explain"])
    if {"shap", "lime"} <= set(runs):
        shap, lime = (Explanation(method=m, values=np.mean([r.values for r in runs[m]], axis=0),
                                  feature_names=runs[m][0].feature_names, signed=True) for m in ("shap", "lime"))
        floor = noise_baseline(runs["shap"], runs["lime"], rank_correlation, "local").noise_floor
        figures["local_shap_vs_lime"] = plot_local_agreement(shap, lime, rank_correlation, "Rank correlation", floor)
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


def summary_lines(analysis) -> list[str]:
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
    lines += [f"  {name:<20}{value:.3f}" for name, value in p.items()]
    lines += ["", "## Is the disagreement beyond seed noise? (global, rank correlation)"]
    for r in noise_results(analysis):
        verdict = "beyond noise" if r.beyond_noise else "within noise"
        lines.append(f"{METHOD_NAMES[r.method_a]} – {METHOD_NAMES[r.method_b]}: {verdict}. Agreement "
                     f"{r.cross.mean:.2f}, noise floor {r.noise_floor:.2f}, gap {r.gap:+.2f}.")
    pairs = correlated_pairs(analysis.X, 0.8)
    lines += ["", "## Correlated features (|r| >= 0.8, Pearson)",
              f"{len(pairs)} pairs" + (" — a likely cause of disagreement for permutation importance."
                                       if pairs else ".")]
    return lines


def write_pdf_report(analysis, path: str | Path) -> Path:
    _check(analysis)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs, k = analysis.runs, analysis.settings.k
    importance = {"feature": "Feature"}
    for m in runs:
        importance[m], importance[f"{m}_rank"] = METHOD_NAMES[m], "Rank"
    agreement = agreement_table(mean_global(runs), k=k)
    agreement["pair"] = [f"{METHOD_NAMES[a]} – {METHOD_NAMES[b]}"
                         for a, b in zip(agreement["method_a"], agreement["method_b"])]
    pages = [_text_page("ConcordXAI report", summary_lines(analysis)),
             _table_page("Global importance and rank by method (mean over the seeds)",
                         results_table(runs), importance),
             _table_page("Agreement between methods (global)", agreement,
                         {"pair": "Pair", "feature_agreement": f"Feature agr. (k={k})",
                          "rank_agreement": f"Rank agr. (k={k})", "rank_correlation": "Rank corr.",
                          "pairwise_rank_agreement": "Pairwise rank agr."}, decimals=2)]
    pairs = correlated_pairs(analysis.X, 0.8)
    if pairs:
        pages.append(_table_page("Correlated feature pairs (|r| >= 0.8, Pearson)", correlated_pairs_table(pairs),
                                 {"feature_a": "Feature A", "feature_b": "Feature B",
                                  "correlation": "Correlation"}, decimals=3))
    pages += list(analysis_figures(analysis).values())
    with PdfPages(path) as pdf:
        for fig in pages:
            pdf.savefig(fig)
    return path


# Writes everything chosen into `folder` and returns the paths written.
def export_all(analysis, folder: str | Path, pdf: bool = True, tables: bool = True,
               figures: bool = True, meta: bool = True) -> list[Path]:
    _check(analysis)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if pdf:
        written.append(write_pdf_report(analysis, folder / "report.pdf"))
    if tables:
        runs = analysis.runs
        all_runs = [r for rs in runs.values() for r in rs]
        written += [
            export_explanations(all_runs, folder / "explanations.csv"),
            export_global_importance(all_runs, folder / "global_importance.csv"),
            export_table(results_table(runs), folder / "results.csv"),
            export_agreement(mean_global(runs), folder / "agreement_global.csv", k=analysis.settings.k),
            export_stability(noise_results(analysis), folder / "noise_baseline.csv", "rank_correlation", "global"),
            export_table(correlated_pairs_table(correlated_pairs(analysis.X, 0.8)), folder / "correlated_pairs.csv"),
            export_table(performance_table(analysis.performance), folder / "performance.csv"),
        ]
    if figures:
        for name, fig in analysis_figures(analysis).items():
            written.append(export_figure(fig, folder / "figures" / f"{name}.png"))
    if meta:
        written.append(export_metadata(folder / "metadata.json", settings_dict(analysis), input_files(analysis)))
    return written