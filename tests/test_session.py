"""The GUI's analysis logic (no window needed). The tiny files come from conftest.py."""

import pytest

import numpy as np

from concordxai.session import Analysis, Cancelled, Settings, bootstrap_rows, format_remaining, remaining_seconds


@pytest.fixture
def loaded(files):
    analysis = Analysis()
    analysis.load(files / "model.joblib", files / "data.csv", "label", files / "train.csv")
    return analysis


def test_load_fills_everything(loaded):
    assert loaded.loaded and not loaded.has_results
    assert loaded.feature_names == ["age", "income", "debt", "income_copy"]
    assert loaded.classes == [0, 1]
    summary = loaded.summary()
    assert summary["Test rows"] == "40"
    assert summary["Training rows"] == "30"
    assert summary["Features"].startswith("4")
    assert set(loaded.performance) == {"accuracy", "balanced_accuracy", "f1", "roc_auc", "majority_baseline"}


def test_training_data_is_optional(files):
    analysis = Analysis()
    analysis.load(files / "model.joblib", files / "data.csv", "label")
    assert analysis.X_train is None
    assert analysis.summary()["Training rows"] == "not given"


# A failed load shows an error and keeps the model and data that were loaded before.
def test_failed_load_keeps_previous_state(loaded, files):
    with pytest.raises(ValueError):
        loaded.load(files / "model.joblib", files / "data.csv", "no_such_column")
    with pytest.raises(FileNotFoundError):
        loaded.load(files / "missing.joblib", files / "data.csv", "label")
    assert loaded.loaded and loaded.target == "label"


def test_default_settings_fit_the_data(loaded):
    s = loaded.default_settings()
    assert s.k == 4  # only 4 features, so not the usual 5
    assert s.class_index == 1


@pytest.mark.parametrize("change, message", [
    ({"methods": ["shap"]}, "at least 2 methods"),
    ({"n_seeds": 1}, "at least 2 seeds"),
    ({"k": 5}, "between 1 and 4"),
    ({"n_explain": 0}, "Rows to explain"),
    ({"class_index": 2}, "class"),
])
def test_settings_check(change, message):
    settings = Settings(**{**Settings(k=3).__dict__, **change})
    with pytest.raises(ValueError, match=message):
        settings.check(n_features=4, n_classes=2)


# Runs every method once per seed, reports progress before each run, and keeps the results.
def test_run(loaded):
    steps = []
    settings = Settings(methods=["lime", "permutation"], n_seeds=2, n_explain=3, k=2, n_repeats=2)
    runs = loaded.run(settings, progress=lambda done, total, text: steps.append((done, total, text)))
    assert [len(runs[m]) for m in ["lime", "permutation"]] == [2, 2]
    assert [r.seed for r in runs["lime"]] == [0, 1]
    assert runs["lime"][0].values.shape == (3, 4)
    assert steps[0] == (0, 4, "Running LIME — seed 1 of 2")
    assert steps[-1] == (4, 4, "Finished")
    assert loaded.has_results
    assert loaded.run_description() == "2 methods × 2 seeds · 3 rows explained"


# Cancel stops before the next run and keeps the results of the previous finished run.
def test_cancel_keeps_previous_results(loaded):
    settings = Settings(methods=["lime", "permutation"], n_seeds=2, n_explain=2, k=2, n_repeats=2)
    first = loaded.run(settings)
    calls = []
    with pytest.raises(Cancelled):
        loaded.run(settings, cancelled=lambda: calls.append(1) or len(calls) > 1)  # cancel before the 2nd run
    assert loaded.runs is first


# Loading new data clears the results of the old data.
def test_new_load_clears_results(loaded, files):
    loaded.run(Settings(methods=["lime", "permutation"], n_seeds=2, n_explain=2, k=2, n_repeats=2))
    loaded.load(files / "model.joblib", files / "data.csv", "label")
    assert not loaded.has_results


# Time left: finished runs of a method set its pace; a method not started yet uses the overall average.
def test_remaining_seconds():
    assert remaining_seconds({"shap": [], "lime": []}, {"shap": 5, "lime": 5}) is None  # nothing timed yet
    durations = {"shap": [10.0, 20.0], "lime": [], "permutation": []}
    # shap: 3 left x 15 s; lime and permutation: 5 left each x 15 s (the average so far)
    assert remaining_seconds(durations, {"shap": 3, "lime": 5, "permutation": 5}) == 3 * 15 + 10 * 15


def test_format_remaining():
    assert format_remaining(3) == "about 5 s left"
    assert format_remaining(42) == "about 40 s left"
    assert format_remaining(150) == "about 2 min left"
    assert format_remaining(3900) == "about 1 h 5 min left"


# The progress text gets a time estimate once the first run is done.
def test_progress_shows_time_left(loaded):
    texts = []
    loaded.run(Settings(n_seeds=2, n_explain=3, k=2, n_repeats=2),
               progress=lambda done, total, text: texts.append(text))
    assert "left" not in texts[0]
    assert all("left" in t for t in texts[1:-1])
    assert texts[-1] == "Finished"

# With the default settings each seed also draws new data; with vary_data=False only the seed changes.
def test_vary_data_resamples_rows_for_each_seed(loaded):
    runs = loaded.run(Settings(methods=["shap", "lime", "permutation"], n_seeds=2, n_background=5,
                               n_explain=4, k=2, n_repeats=2))
    shap0, shap1 = runs["shap"]
    lime0 = runs["lime"][0]
    assert shap0.global_rows is not None and len(shap0.global_rows) == 4
    assert not np.array_equal(shap0.global_rows, shap1.global_rows)  # a new bootstrap per seed
    assert not np.array_equal(shap0.global_rows, lime0.global_rows)  # and per method
    assert shap0.values.shape == (4, 4)  # the same explained rows, so the local comparison still works
    assert all(r.settings["vary_data"] for rs in runs.values() for r in rs)


def test_fixed_data_uses_the_same_rows(loaded):
    runs = loaded.run(Settings(methods=["shap", "permutation"], n_seeds=2, n_background=5, n_explain=4, k=2,
                               n_repeats=2, vary_data=False))
    assert all(r.global_rows is None and "vary_data" not in r.settings for rs in runs.values() for r in rs)


# Seed 0 keeps the default background; later seeds draw a new one from the reference data.
def test_shap_background_changes_with_the_seed(loaded, monkeypatch):
    import concordxai.session as session
    backgrounds = []
    real = session.explain_shap
    monkeypatch.setattr(session, "explain_shap",
                        lambda model, background, *args, **kw: backgrounds.append(background) or real(
                            model, background, *args, **kw))
    loaded.run(Settings(methods=["shap", "lime"], n_seeds=3, n_background=5, n_explain=3, k=2))
    assert backgrounds[0].equals(loaded.data["X_background"])
    assert not backgrounds[1].index.equals(backgrounds[2].index)


def test_bootstrap_rows():
    rows = bootstrap_rows(10, seed=3)
    assert len(rows) == 10 and rows.min() >= 0 and rows.max() < 10
    assert np.array_equal(rows, bootstrap_rows(10, seed=3))