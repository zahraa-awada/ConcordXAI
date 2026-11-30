"""
The interactive session is tested by replacing input() with a list of prepared answers.
A tiny dataset and model are made in pytest's tmp_path so the explainers run in a few seconds.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from concordxai.cli import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


# Dataset with 3 features (label is the last column) and a model trained on it.
@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["age", "income", "debt"])
    X["income_copy"] = X["income"] * 2 + rng.normal(scale=0.01, size=40)  # correlated with income
    y = (X["income"] - X["debt"] > 0).astype(int)
    data = X.assign(label=y)
    data.to_csv(tmp_path / "data.csv", index=False)
    joblib.dump(LogisticRegression().fit(X, y), tmp_path / "model.joblib")
    return tmp_path


# Gives the prepared answers one by one in place of the keyboard.
def answer_with(monkeypatch, answers):
    answers = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))


def test_full_session(monkeypatch, files, capsys):
    out = files / "results"
    answer_with(monkeypatch, [
        str(files / "data.csv"),
        "",                        # label: default = last column ("label")
        str(files / "model.joblib"),
        "",                        # continue to step 2
        "",                        # continue to step 3
        "shap lime permutation",
        "2",                       # seeds
        "3",                       # rows to explain
        "",                        # continue to step 4
        "2",                       # k
        "",                        # metric: default = feature_agreement
    ])
    assert main(["--out", str(out)]) == 0
    printed = capsys.readouterr().out

    assert "income - income_copy" in printed  # correlated features are reported in step 1
    assert "Done." in printed
    for name in ["correlated_features.csv", "model_performance.csv", "explanations.csv", "global_importance.csv",
                 "agreement_global.csv", "agreement_local.csv", "stability_global.csv", "stability_local.csv"]:
        assert (out / name).is_file(), name
    for name in ["importance_shap", "shap_beeswarm", "rank_dots", "agreement_global_rank_correlation",
                 "noise_baseline_global", "noise_baseline_local", "local_agreement_feature_agreement"]:
        assert (out / "figures" / f"{name}.png").is_file(), name

    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["settings"]["methods"] == ["shap", "lime", "permutation"]
    assert meta["settings"]["k"] == 2
    assert meta["input_files"]["model"]["name"] == "model.joblib"


# A wrong answer shows an error and asks again; quitting after step 1 still saves the metadata.
def test_wrong_answers_are_asked_again_and_quit(monkeypatch, files, capsys):
    out = files / "results"
    answer_with(monkeypatch, [
        str(files / "missing.csv"),  # does not exist -> asked again
        str(files / "data.csv"),
        "label",                     # label by name
        str(files / "data.csv"),     # not a model file -> asked again
        str(files / "model.joblib"),
        "q",                         # quit before step 2
    ])
    assert main(["--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.count("Error:") == 2
    assert "Done." not in printed
    assert (out / "metadata.json").is_file()
    assert not (out / "model_performance.csv").exists()


# Ctrl+C (or the input ending) stops the session cleanly instead of showing a crash.
def test_ctrl_c_stops_cleanly(monkeypatch, files, capsys):
    def interrupt(prompt=""):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.input", interrupt)
    assert main(["--out", str(files / "results")]) == 0
    assert "Stopped." in capsys.readouterr().out
