"""Saving a finished analysis (report.py): the PDF report, CSV tables, figures and metadata."""

import json
import re

import pytest

from concordxai.io.export import metrics_for
from concordxai.report import (
    ExportView,
    analysis_figures,
    export_all,
    local_rows_table,
    noise_table,
    summary_lines,
    tie_note,
    write_pdf_report,
)
from concordxai.core.explanation import Explanation
from concordxai.session import Analysis, Settings


# The tie warning names only the methods whose top k was decided by a tie at place k.
def test_tie_note():
    import numpy as np
    names = ["a", "b", "c", "d"]
    tied = Explanation(method="permutation", values=np.array([0.5, 0.0, 0.0, 0.0]), feature_names=names, signed=False)
    clear = Explanation(method="shap", values=np.array([0.5, 0.4, 0.2, 0.1]), feature_names=names, signed=False)
    note = tie_note([tied, clear], k=2)
    assert "Permutation" in note and "SHAP" not in note
    assert tie_note([clear], k=2) == ""


# A small finished analysis on the tiny files from conftest.py.
@pytest.fixture
def finished(files):
    analysis = Analysis()
    analysis.load(files / "model.joblib", files / "data.csv", "label", files / "train.csv")
    analysis.run(Settings(n_seeds=2, n_background=10, n_explain=3, k=2, n_repeats=2))
    return analysis


# Exporting before a run is refused with a clear message.
def test_export_needs_a_run(files, tmp_path):
    analysis = Analysis()
    analysis.load(files / "model.joblib", files / "data.csv", "label")
    with pytest.raises(ValueError, match="Run the analysis"):
        export_all(analysis, tmp_path / "out")


# Everything is written: the PDF, eight CSV tables, the figures and the metadata.
def test_export_all_writes_every_file(finished, tmp_path):
    out = tmp_path / "out"
    written = export_all(finished, out)
    names = {p.name for p in written}
    assert {"report.pdf", "results.csv", "agreement_global.csv", "agreement_local_rows.csv", "noise_baseline.csv",
            "correlated_pairs.csv", "performance.csv", "metadata.json"} <= names
    assert all(p.exists() for p in written)
    # With the default view, the figures are the ones the steps show first.
    for name in ["importance_shap", "importance_lime", "importance_permutation", "shap_summary", "rank_by_method",
                 "agreement_rank_correlation", "noise_baseline_global_rank_correlation",
                 "local_agreement_feature_agreement"]:
        assert (out / "figures" / f"{name}.png").exists(), name
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["settings"]["seeds"] == 2 and "model" in meta["input_files"]


# The figures follow the metric, level and threshold chosen in the GUI steps.
def test_figures_follow_the_view(finished, tmp_path):
    view = ExportView(agreement_metric="feature_agreement", noise_metric="sign_agreement", noise_level="local",
                      local_metric="rank_correlation", correlation_threshold=0.99, correlation_method="spearman")
    out = tmp_path / "out"
    export_all(finished, out, view=view)
    figures = {p.stem for p in (out / "figures").iterdir()}
    assert {"agreement_feature_agreement", "noise_baseline_local_sign_agreement",
            "local_agreement_rank_correlation"} <= figures
    assert "noise_baseline_global_rank_correlation" not in figures
    text = "\n".join(summary_lines(finished, view))
    assert "(local, sign agreement (k = 2))" in text
    assert text.count("self-agreement") == 1  # local: only SHAP vs LIME
    assert "|r| >= 0.99, Spearman" in text
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["settings"]["correlation_method"] == "spearman"


# A view that does not fit the run is refused with a clear message.
def test_view_must_fit_the_run(finished, tmp_path):
    with pytest.raises(ValueError, match="local only"):
        export_all(finished, tmp_path / "out", view=ExportView(noise_metric="sign_agreement"))
    no_lime = Analysis()
    no_lime.load(finished.model_path, finished.test_path, "label")
    no_lime.run(Settings(methods=["shap", "permutation"], n_seeds=2, n_background=10, n_explain=3, k=2,
                         n_repeats=2))
    with pytest.raises(ValueError, match="SHAP and LIME"):
        export_all(no_lime, tmp_path / "out", view=ExportView(noise_level="local"))
    written = export_all(no_lime, tmp_path / "ok")  # global only: works, and no local table
    assert "agreement_local_rows.csv" not in {p.name for p in written}


# The noise baseline table holds every metric at every level, whatever the view.
def test_noise_table_has_every_metric(finished):
    table = noise_table(finished)
    for level, n_pairs in [("global", 3), ("local", 1)]:
        rows = table[table["level"] == level]
        assert sorted(rows["metric"].unique()) == sorted(metrics_for(level))
        assert len(rows) == n_pairs * len(metrics_for(level))


# The Local step for every row: the predicted probability and the six metrics.
def test_local_rows_table(finished):
    table = local_rows_table(finished)
    assert list(table.columns) == ["row", "predicted_probability", *metrics_for("local")]
    assert len(table) == 3
    assert table["predicted_probability"].between(0, 1).all()
    assert not table.isna().any().any()


# Only the ticked outputs are written.
def test_export_only_what_is_chosen(finished, tmp_path):
    written = export_all(finished, tmp_path / "out", pdf=False, tables=False, figures=False, meta=True)
    assert [p.name for p in written] == ["metadata.json"]


# The PDF has the summary, four table pages (importance, agreement, noise, and the correlated pair the
# tiny data has) and one page per figure.
def test_pdf_report_pages(finished, tmp_path):
    path = write_pdf_report(finished, tmp_path / "report.pdf")
    pages = len(re.findall(rb"/Type /Page\b(?!s)", path.read_bytes()))  # page objects in the PDF
    assert pages == 1 + 4 + len(analysis_figures(finished))


# The summary gives a verdict for each of the three pairs and flags the correlated pair.
def test_summary_mentions_verdicts_and_correlations(finished):
    text = "\n".join(summary_lines(finished))
    assert text.count("self-agreement") == 3
    assert "1 pairs" in text