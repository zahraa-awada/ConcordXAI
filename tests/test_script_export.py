"""The exported Python script (script_export.py): it is valid Python, and running it reproduces the analysis."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import concordxai
from concordxai.report import ExportView, export_all
from concordxai.script_export import RERUN_FOLDER, SCRIPT_NAME, export_script, generate_script
from concordxai.session import Analysis, Settings

SMALL = Settings(n_seeds=2, n_background=10, n_explain=3, k=2, n_repeats=2)  # fast, still every method


@pytest.fixture
def analysis(files):
    a = Analysis()
    a.load(files / "model.joblib", files / "data.csv", "label", files / "train.csv")
    a.run(SMALL)
    return a


# Runs a script with this Python, finding the concordxai package even when it is not installed.
def run_script(path: Path) -> subprocess.CompletedProcess:
    package_parent = str(Path(concordxai.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": package_parent + os.pathsep + os.environ.get("PYTHONPATH", "")}
    return subprocess.run([sys.executable, str(path)], capture_output=True, text=True, env=env, timeout=600)


# The script is valid Python and holds the inputs, the settings and the export choices.
def test_script_contains_the_analysis(analysis, files):
    view = ExportView(noise_metric="feature_agreement")
    script = generate_script(analysis, view)
    compile(script, SCRIPT_NAME, "exec")  # raises SyntaxError if the script is broken
    assert repr(str(files / "model.joblib")) in script
    assert "'label'" in script
    assert "n_seeds=2" in script and "n_repeats=2" in script
    assert "noise_metric='feature_agreement'" in script


# Without a finished run there is nothing to reproduce.
def test_script_needs_results(files):
    a = Analysis()
    a.load(files / "model.joblib", files / "data.csv", "label")
    with pytest.raises(ValueError, match="Run the analysis"):
        generate_script(a, ExportView())


# export_all(script=True) adds analysis.py to the other outputs.
def test_export_all_writes_the_script(analysis, tmp_path):
    written = export_all(analysis, tmp_path / "out", pdf=False, figures=False, script=True)
    assert tmp_path / "out" / SCRIPT_NAME in written


# Running the script repeats the analysis: same importances, its own results folder, a printed verdict.
def test_running_the_script_reproduces_the_results(analysis, tmp_path):
    export_all(analysis, tmp_path, pdf=False, figures=False, meta=False)
    path = export_script(analysis, ExportView(), tmp_path / SCRIPT_NAME)

    result = run_script(path)

    assert result.returncode == 0, result.stderr
    assert "effect" in result.stdout  # one verdict line per pair of methods
    rerun = tmp_path / RERUN_FOLDER
    assert (rerun / "report.pdf").exists()
    original = pd.read_csv(tmp_path / "global_importance.csv")
    repeated = pd.read_csv(rerun / "global_importance.csv")
    pd.testing.assert_frame_equal(original, repeated)  # same seeds, same numbers


# Input paths are relative to the script, so a copied folder (another computer) still works.
def test_script_works_after_moving_the_folder(files, tmp_path):
    project = tmp_path / "project"
    shutil.copytree(files, project)
    a = Analysis()
    a.load(project / "model.joblib", project / "data.csv", "label", project / "train.csv")
    a.run(SMALL)
    path = export_script(a, ExportView(), project / "results" / SCRIPT_NAME)
    assert "'../model.joblib'" in path.read_text()

    moved = tmp_path / "somewhere_else"
    shutil.move(str(project), moved)
    result = run_script(moved / "results" / SCRIPT_NAME)
    assert result.returncode == 0, result.stderr
    assert (moved / "results" / RERUN_FOLDER / "report.pdf").exists()


# A missing input file gives a clear message instead of a traceback.
def test_script_says_which_file_is_missing(analysis, tmp_path):
    path = export_script(analysis, ExportView(), tmp_path / SCRIPT_NAME)
    path.write_text(path.read_text().replace("'model_path': '", "'model_path': 'missing/"))
    result = run_script(path)
    assert result.returncode != 0
    assert "Input file not found" in result.stderr