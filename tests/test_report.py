"""Saving a finished analysis (report.py): the PDF report, CSV tables, figures and metadata."""

import json
import re

import pytest

from concordxai.report import analysis_figures, export_all, summary_lines, write_pdf_report
from concordxai.session import Analysis, Settings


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


# Everything is written: the PDF, seven CSV tables, the figures and the metadata.
def test_export_all_writes_every_file(finished, tmp_path):
    out = tmp_path / "out"
    written = export_all(finished, out)
    names = {p.name for p in written}
    assert {"report.pdf", "results.csv", "agreement_global.csv", "noise_baseline.csv",
            "correlated_pairs.csv", "performance.csv", "metadata.json"} <= names
    assert all(p.exists() for p in written)
    assert (out / "figures" / "noise_baseline.png").exists()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["settings"]["seeds"] == 2 and "model" in meta["input_files"]


# Only the ticked outputs are written.
def test_export_only_what_is_chosen(finished, tmp_path):
    written = export_all(finished, tmp_path / "out", pdf=False, tables=False, figures=False, meta=True)
    assert [p.name for p in written] == ["metadata.json"]


# The PDF has the summary, three table pages (the tiny data has a correlated pair) and one page per figure.
def test_pdf_report_pages(finished, tmp_path):
    path = write_pdf_report(finished, tmp_path / "report.pdf")
    pages = len(re.findall(rb"/Type /Page\b(?!s)", path.read_bytes()))  # page objects in the PDF
    assert pages == 1 + 3 + len(analysis_figures(finished))


# The summary gives a verdict for each of the three pairs and flags the correlated pair.
def test_summary_mentions_verdicts_and_correlations(finished):
    text = "\n".join(summary_lines(finished))
    assert text.count("noise floor") == 3
    assert "1 pairs" in text