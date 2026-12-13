"""
The interactive session is tested by replacing input() with a list of prepared answers.
The tiny dataset and model come from the `files` fixture in conftest.py.
"""

import json
import concordxai
import pytest

from concordxai.cli import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert concordxai.__version__ in capsys.readouterr().out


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


# ---- without questions (--model, --test, --label) ----

SMALL = ["--seeds", "2", "--background", "10", "--explain", "3", "--k", "2", "--repeats", "2"]


# input() must never be called when the flags are given.
def no_questions(monkeypatch):
    def fail(prompt=""):
        raise AssertionError(f"asked a question: {prompt}")
    monkeypatch.setattr("builtins.input", fail)


# The whole analysis runs from the flags and saves the same outputs as the GUI, plus the script.
def test_batch_run(monkeypatch, files, capsys):
    no_questions(monkeypatch)
    out = files / "results"
    code = main(["--model", str(files / "model.joblib"), "--test", str(files / "data.csv"), "--label", "label",
                 "--train", str(files / "train.csv"), "--class", "1", "--out", str(out), *SMALL])
    assert code == 0
    for name in ("report.pdf", "noise_baseline.csv", "metadata.json", "analysis.py"):
        assert (out / name).exists(), name
    printed = capsys.readouterr().out
    assert "SHAP - LIME" in printed and "too few seeds" in printed  # SMALL uses 2 seeds
    settings = json.loads((out / "metadata.json").read_text())["settings"]
    assert settings["seeds"] == 2 and settings["k"] == 2
    assert settings["vary_data"] is True


# --fixed-data keeps the same data for every seed, and the metadata records it.
def test_batch_fixed_data(monkeypatch, files):
    no_questions(monkeypatch)
    out = files / "results"
    code = main(["--model", str(files / "model.joblib"), "--test", str(files / "data.csv"), "--label", "label",
                 "--methods", "lime,permutation", "--fixed-data", "--out", str(out), *SMALL])
    assert code == 0
    assert json.loads((out / "metadata.json").read_text())["settings"]["vary_data"] is False


# Only some methods, chosen by name.
def test_batch_methods(monkeypatch, files):
    no_questions(monkeypatch)
    out = files / "results"
    assert main(["--model", str(files / "model.joblib"), "--test", str(files / "data.csv"), "--label", "label",
                 "--methods", "shap,permutation", "--out", str(out), *SMALL]) == 0
    assert json.loads((out / "metadata.json").read_text())["settings"]["methods"] == ["shap", "permutation"]


# Mistakes give a clear message and exit code 1, without a traceback.
@pytest.mark.parametrize("extra, message", [
    (["--class", "7"], "Unknown class"),
    (["--methods", "shap,magic"], "magic"),
])
def test_batch_errors(monkeypatch, files, capsys, extra, message):
    no_questions(monkeypatch)
    code = main(["--model", str(files / "model.joblib"), "--test", str(files / "data.csv"), "--label", "label",
                 "--out", str(files / "results"), *SMALL, *extra])
    assert code == 1
    assert message in capsys.readouterr().out


def test_batch_needs_model_test_and_label(files):
    with pytest.raises(SystemExit) as exc:
        main(["--model", str(files / "model.joblib")])
    assert exc.value.code == 2  # argparse's error code