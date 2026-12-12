"""Opens the real window and clicks through Load -> Settings -> Run.

Skipped where no window can be opened (e.g. Linux CI without a screen) or ttkbootstrap is not installed.
"""

import time
import tkinter as tk

import pytest

ttk = pytest.importorskip("ttkbootstrap")

from concordxai.gui.app import LOAD, SETTINGS, TABS, App  # noqa: E402
from concordxai.gui.noise_tab import VERDICT_STATES  # noqa: E402

DIAGNOSTICS, RESULTS = TABS.index("7 Diagnostics"), TABS.index("3 Results")


# ttkbootstrap allows only one main window per process, so all the tests share one window.
@pytest.fixture(scope="module")
def root():
    try:
        window = ttk.Window(title="test", theme="bootstrap-light")
    except tk.TclError as e:
        pytest.skip(f"No screen available to open a window: {e}")
    window.withdraw()  # do not flash the window on screen
    yield window
    window.destroy()


# A fresh App for every test, built inside the shared window after clearing the previous one.
@pytest.fixture
def app(root):
    for child in root.winfo_children():
        child.destroy()
    yield App(root)
    for child in root.winfo_children():
        child.destroy()


# Lets the window process its events until `done()` is true (the run happens in a background thread).
def wait_until(app, done, timeout=60):
    end = time.time() + timeout
    while not done():
        if time.time() > end:
            raise TimeoutError
        app.root.update()
        time.sleep(0.05)


# Shown only once the run is fully done and every step has been updated. (The progress bar's own
# "Finished" appears a moment earlier, before the results reach the window.)
FINISHED = "Finished ·"


def load(app, files):
    app.load_tab.model_path.set(str(files / "model.joblib"))
    app.load_tab.test_path.set(str(files / "data.csv"))
    app.load_tab.check()


def preview_text(app, index):
    return app.pages[index].status.cget("text")


# At the start only Load is ready, but every step can be opened to see what it will contain.
def test_every_step_can_be_opened_at_start(app):
    assert len(TABS) == 8
    assert app.tab_ready(LOAD)
    assert not any(app.tab_ready(i) for i in range(SETTINGS, len(TABS)))
    for i in range(len(TABS)):
        app.select(i)
        assert app.steps.active == i
    assert "Load a model and data first" in preview_text(app, RESULTS)
    assert str(app.settings_tab.run_button.cget("state")) == "disabled"


def test_choosing_the_test_file_guesses_the_label(app, files):
    app.load_tab.test_path.set(str(files / "data.csv"))
    assert app.load_tab.label.get() == "label"
    assert list(app.load_tab.label_box.cget("values")) == ["age", "income", "debt", "income_copy", "label"]


def test_check_shows_an_error(app, files):
    app.load_tab.model_path.set(str(files / "data.csv"))  # not a model
    app.load_tab.test_path.set(str(files / "data.csv"))
    app.load_tab.check()
    assert app.load_tab.result_title.cget("text").startswith("✗")
    assert not app.tab_ready(SETTINGS)


# After Check: Settings and Diagnostics are ready (they only need the data); the result steps wait for a run.
def test_load_then_change_input(app, files):
    load(app, files)
    assert app.load_tab.result_title.cget("text") == "✓ Model and data are compatible"
    assert app.tab_ready(SETTINGS) and app.tab_ready(DIAGNOSTICS) and not app.tab_ready(RESULTS)
    assert "Run the analysis first" in preview_text(app, RESULTS)
    assert str(app.settings_tab.run_button.cget("state")) == "normal"
    assert app.settings_tab.number_vars["k"].get() == "4"  # 4 features
    assert app.settings_tab.class_var.get() == "1"

    app.load_tab.train_path.set(str(files / "train.csv"))  # any change -> Check again
    assert not app.tab_ready(SETTINGS) and not app.analysis.loaded
    assert "Check again" in app.load_tab.result_title.cget("text")
    assert str(app.settings_tab.run_button.cget("state")) == "disabled"


def test_bad_setting_is_shown_without_running(app, files):
    load(app, files)
    app.settings_tab.number_vars["n_seeds"].set("1")
    app.settings_tab.start()
    assert "at least 2 seeds" in app.settings_tab.progress_text.cget("text")
    assert not app.settings_tab.running


def test_run_in_background_makes_result_steps_ready(app, files):
    load(app, files)
    tab = app.settings_tab
    tab.method_vars["shap"].set(False)
    for name, value in {"n_seeds": "2", "n_explain": "3", "k": "2", "n_repeats": "2"}.items():
        tab.number_vars[name].set(value)

    tab.start()
    assert app.load_tab.locked  # Load can be seen but not changed while running
    wait_until(app, lambda: tab.progress_text.cget("text").startswith(FINISHED))

    assert not app.load_tab.locked
    not_ready = [TABS[i] for i in range(len(TABS)) if not app.tab_ready(i)]
    assert not_ready == [], f"steps not ready after the run: {not_ready} (loaded={app.analysis.loaded})"
    assert app.results_tab.showing_results  # the Results step now shows real content
    assert tab.progress_text.cget("text").startswith("Finished")
    assert app.status.cget("text") == "Run finished · 2 methods × 2 seeds · 3 rows explained"
    assert set(app.analysis.runs) == {"lime", "permutation"}


# After a run, the Results step shows one table row per feature and a plot; the views follow the method.
def test_results_tab_after_run(app, files):
    load(app, files)
    tab = app.settings_tab
    for name, value in {"n_seeds": "2", "n_explain": "3", "k": "2", "n_repeats": "2"}.items():
        tab.number_vars[name].set(value)
    tab.start()
    wait_until(app, lambda: tab.progress_text.cget("text").startswith(FINISHED))

    results = app.results_tab
    app.select(RESULTS)
    assert results.showing_results
    assert len(results.table.rows()) == 4  # one row per feature
    assert results.figure.figure is not None

    results.method.set("SHAP")
    results._method_changed()
    assert list(results.view_box.cget("values")) == ["Bar chart", "SHAP summary (beeswarm)", "One explained row"]
    results.view.set("One explained row")
    results._view_changed()
    assert results.row_controls.winfo_manager() == "pack"  # the row picker appears for this view

    results.method.set("Permutation")
    results._method_changed()
    assert list(results.view_box.cget("values")) == ["Bar chart"]  # global method: bars only
    assert results.view.get() == "Bar chart"

    results.table.sort("feature")
    assert [r[0] for r in results.table.rows()] == sorted(app.analysis.feature_names)


# Agreement step: the rank plot, a heatmap for the chosen metric, and one table row per pair of methods.
def test_agreement_tab_after_run(app, files):
    load(app, files)
    tab = app.settings_tab
    for name, value in {"n_seeds": "2", "n_explain": "3", "k": "2", "n_repeats": "2"}.items():
        tab.number_vars[name].set(value)
    tab.start()
    wait_until(app, lambda: tab.progress_text.cget("text").startswith(FINISHED))

    agreement = app.agreement_tab
    assert agreement.showing_results
    assert len(agreement.table.rows()) == 4  # one row per global metric
    assert list(agreement.table.columns)[1:] == ["SHAP – LIME", "SHAP – Permutation", "LIME – Permutation"]
    assert agreement.ranks.figure is not None and agreement.heatmap.figure is not None
    # Global level: only the four unsigned metrics, top-k ones labelled with k.
    assert list(agreement.metric_box.cget("values")) == [
        "Feature agreement (k = 2)", "Rank agreement (k = 2)", "Rank correlation", "Pairwise rank agreement"]
    agreement.metric.set("Feature agreement (k = 2)")
    agreement.draw_heatmap()
    assert agreement.heatmap.figure.axes[0].get_title() == "Feature agreement"


# Noise step: one panel and one table row per pair; a verdict sentence per pair; Local = SHAP vs LIME only.
def test_noise_tab_after_run(app, files):
    load(app, files)
    tab = app.settings_tab
    for name, value in {"n_seeds": "3", "n_explain": "3", "k": "2", "n_repeats": "2"}.items():
        tab.number_vars[name].set(value)
    tab.start()
    wait_until(app, lambda: tab.progress_text.cget("text").startswith(FINISHED))

    noise = app.noise_tab
    assert noise.showing_results
    assert len(noise.table.rows()) == 3 and len(noise.figure.figure.axes) == 3
    assert len(noise.verdicts.winfo_children()) == 3
    assert all(row[-1] in VERDICT_STATES for row in noise.table.rows())  # 3 seeds: "Too few seeds"

    noise.level.set("Local (row by row, SHAP vs LIME)")
    noise._level_changed()
    assert len(noise.table.rows()) == 1 and len(noise.figure.figure.axes) == 1
    assert len(noise.metric_box.cget("values")) == 6  # all six metrics at the local level


# Local step: six numbers per row, the row plot and the spread plot; moving between rows works.
def test_local_tab_after_run(app, files):
    load(app, files)
    tab = app.settings_tab
    for name, value in {"n_seeds": "2", "n_explain": "3", "k": "2", "n_repeats": "2"}.items():
        tab.number_vars[name].set(value)
    tab.start()
    wait_until(app, lambda: tab.progress_text.cget("text").startswith(FINISHED))

    local = app.local_tab
    assert local.showing_results and local.available
    assert all(label.cget("text") for label in local.metric_values.values())  # six numbers filled in
    assert local.row_figure.figure is not None and local.spread_figure.figure is not None
    assert local.prediction.cget("text").startswith("Predicted probability of class 1")
    local.step_row(1)
    assert local.row_index == 1
    local.step_row(-5)  # cannot go before the first row
    assert local.row_index == 1


# Without SHAP the step explains why it has nothing to show.
def test_local_tab_needs_shap_and_lime(app, files):
    load(app, files)
    tab = app.settings_tab
    tab.method_vars["shap"].set(False)
    for name, value in {"n_seeds": "2", "n_explain": "3", "k": "2", "n_repeats": "2"}.items():
        tab.number_vars[name].set(value)
    tab.start()
    wait_until(app, lambda: tab.progress_text.cget("text").startswith(FINISHED))
    assert not app.local_tab.available
    assert "needs both SHAP and LIME" in app.local_tab.missing.cget("text")


# Diagnostics step: ready right after Check (no run needed); finds the correlated pair in the tiny data.
def test_diagnostics_tab_after_check(app, files):
    load(app, files)
    diagnostics = app.diagnostics_tab
    assert diagnostics.showing_results
    rows = diagnostics.pairs.rows()
    assert len(rows) == 1 and {rows[0][0], rows[0][1]} == {"income", "income_copy"}
    assert len(diagnostics.performance.rows()) == 5
    assert "ROC AUC" in diagnostics.performance_note.cget("text")
    diagnostics.threshold.set("abc")
    diagnostics.draw_pairs()
    assert "must be a number" in diagnostics.pairs_note.cget("text")


# Export step: saves the chosen outputs into the folder and says so.
def test_export_tab_saves_files(app, files, tmp_path):
    load(app, files)
    tab = app.settings_tab
    for name, value in {"n_seeds": "2", "n_explain": "3", "k": "2", "n_repeats": "2"}.items():
        tab.number_vars[name].set(value)
    tab.start()
    wait_until(app, lambda: tab.progress_text.cget("text").startswith(FINISHED))

    export = app.export_tab
    assert export.showing_results
    export.folder.set(str(tmp_path / "out"))
    export.choices["figures"].set(False)
    export.export()
    assert export.status.cget("text").startswith("✓ Saved")
    assert (tmp_path / "out" / "report.pdf").exists() and (tmp_path / "out" / "results.csv").exists()
    assert not (tmp_path / "out" / "figures").exists()  # unticked, so not written
    assert (tmp_path / "out" / "analysis.py").exists()  # the Python script is ticked by default

    # The figures follow what the other steps show.
    app.agreement_tab.metric.set("Feature agreement (k = 2)")
    app.noise_tab.level.set("Local (row by row, SHAP vs LIME)")
    app.noise_tab._level_changed()
    app.noise_tab.metric.set("Sign agreement (k = 2)")
    app.local_tab.metric.set("Rank correlation")
    app.diagnostics_tab.coefficient.set("Spearman")
    view = app.export_view()
    assert (view.agreement_metric, view.noise_metric, view.noise_level, view.local_metric,
            view.correlation_method) == ("feature_agreement", "sign_agreement", "local", "rank_correlation",
                                         "spearman")
    export.folder.set(str(tmp_path / "out2"))
    export.choices["figures"].set(True)
    export.export()
    figures = {p.stem for p in (tmp_path / "out2" / "figures").iterdir()}
    assert {"agreement_feature_agreement", "noise_baseline_local_sign_agreement",
            "local_agreement_rank_correlation"} <= figures


# The Help menu belongs to its button (Tk opens it only then) and has the four entries; there is no File menu.
def test_help_menu(app):
    menu = app.help_menu
    labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1) if menu.type(i) == "command"]
    assert labels == ["How to use ConcordXAI", "How the methods work", "What the metrics mean", "About ConcordXAI"]
    assert str(menu).startswith(str(menu.master))  # the menu is a child of the Help button


# Writing an input again with the same value (Tk can do this) keeps the check; a real change undoes it.
def test_same_value_keeps_the_check(app, files):
    load(app, files)
    app.load_tab.test_path.set(app.load_tab.test_path.get())  # same value again
    assert app.analysis.loaded
    app.load_tab.train_path.set(str(files / "train.csv"))     # a real change
    assert not app.analysis.loaded