"""The ConcordXAI window: a header, a step bar, one page per step, and a status bar.

    1 Load  2 Settings  3 Results  4 Agreement  5 Noise  6 Local  7 Diagnostics  8 Export

Every step can be opened at any time so the user sees what is ahead. A step without data yet
shows a preview of what it will contain and what it is waiting for (see steps.py).
`python -m concordxai` calls run().
"""

from __future__ import annotations

import tkinter as tk

import ttkbootstrap as ttk
from ttkbootstrap.dialogs import Messagebox

from concordxai import __version__
from concordxai.logging_config import setup_logging
from concordxai.gui import style
from concordxai.gui.agreement_tab import AgreementTab
from concordxai.gui.diagnostics_tab import COEFFICIENTS, DiagnosticsTab
from concordxai.gui.export_tab import ExportTab
from concordxai.gui.load_tab import LoadTab
from concordxai.gui.local_tab import LocalTab
from concordxai.gui.noise_tab import NoiseTab
from concordxai.gui.results_tab import ResultsTab
from concordxai.session import Analysis
from concordxai.gui.settings_tab import SettingsTab
from concordxai.gui.steps import LOAD, LOADED, NAMES, RUN, SETTINGS, STEPS, PreviewPage, ResultPage
from concordxai.gui.style import Fonts
from concordxai.report import ExportView

TABS = NAMES  # "1 Load", "2 Settings", ...
FIRST_RESULT_TAB = 2
RESULTS, AGREEMENT, NOISE, LOCAL, DIAGNOSTICS, EXPORT = 2, 3, 4, 5, 6, 7


# Texts of the Help menu: (window title, text).
HOW_TO = ("How to use ConcordXAI", """\
1 Load — choose your trained scikit-learn model (.joblib / .pkl / .skops), a test CSV with the labels and, \
optionally, the training CSV. Pick the label column and press Check.
2 Settings — choose the methods and settings, then Run. The window stays usable while it runs.
3 Results — what each method says on its own.
4 Agreement — how far the methods agree on the ranking of the features.
5 Noise — whether that disagreement is bigger than each method's own seed-to-seed noise.
6 Local — SHAP vs LIME for one explained row at a time.
7 Diagnostics — correlated features and model performance (available right after Check).
8 Export — save a PDF report, CSV tables, figures, metadata and a Python script that re-runs the analysis.""")

METHODS_HELP = ("How the methods work", """\
All three methods answer "which features matter most to this model?", but in different ways, \
so they can disagree.

SHAP (SHapley Additive exPlanations)
Explains one row at a time. It starts from the model's average prediction and asks how each \
feature's value in this row moved the prediction away from that average. To be fair to every \
feature, it tries the features in many combinations and gives each one its average effect. \
The effects add up exactly to the gap between this row's prediction and the average. Positive \
pushes the prediction up, negative pushes it down. Averaging their size over many rows gives a \
global ranking.

LIME (Local Interpretable Model-agnostic Explanations)
Explains one row at a time. It makes many slightly changed copies of the row, asks the model to \
predict each one, and fits a simple linear model that imitates the model near that row. The weights \
of that simple model are the explanation: their size is the importance, their sign the direction. \
Because the copies are random, results change a little from seed to seed.

Permutation importance
Explains the model as a whole, not single rows. It shuffles one feature's column in the test data, \
which breaks its link with the label, and measures how much the model's score drops. A big drop \
means the model relies on that feature; no drop means it barely uses it. Shuffling is random, so it \
is repeated and averaged. It gives no sign, and correlated features can share or hide each other's \
importance.

In short: SHAP and LIME say how each feature moved a prediction (local, signed); permutation says \
how much the model's accuracy depends on each feature (global, unsigned).""")

METRICS_HELP = ("What the metrics mean", """\
All metrics go from 0 (no agreement) to 1 (full agreement); rank correlation goes from -1 to 1.
k = the number of top features compared (set on 2 Settings).

Feature agreement — share of the top-k features that both methods pick.
Rank agreement — share of the top-k positions where both methods put the same feature.
Sign agreement — share of the top-k features picked by both with the same sign (rows only).
Signed rank agreement — same position and same sign (rows only).
Rank correlation — Spearman correlation between the ranks of all features.
Pairwise rank agreement — share of feature pairs that both methods order the same way.

Ties — features with exactly the same importance (often 0) share a rank, the average of their \
positions, in every metric. In pairwise rank agreement a tie only matches a tie. If a tie falls on the \
k-th place, the tied features enter the top k in column order, and the Agreement step says so.

Effect — self-agreement of the noisier method minus the agreement between the methods. Beyond noise if \
p <= 0.05 (at least 3 seeds); small if the effect is below 0.1 (1/k for the top-k metrics).""")


def about() -> tuple[str, str]:
    return ("About ConcordXAI", f"ConcordXAI {__version__}\n\nMeasures how much SHAP, LIME and permutation "
            "importance agree when they explain the same model, and whether their disagreement is bigger "
            "than seed noise.")

class App:
    def __init__(self, root: ttk.Window) -> None:
        self.root = root
        self.analysis = Analysis()
        style.setup(root)
        root.title("ConcordXAI")
        root.geometry("1280x800")
        root.minsize(1100, 700)

        self._header()
        self.steps = style.StepBar(root, TABS, on_select=self.select)
        self.steps.pack(side="top", fill="x")
        self._status_bar()  # packed before the pages so it keeps its place when the window shrinks

        container = style.page(root)
        container.pack(fill="both", expand=True)
        container.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)

        self.load_tab = LoadTab(container, self.analysis, on_loaded=self.loaded, on_changed=self.inputs_changed,
                                on_next=lambda: self.select(SETTINGS))
        self.settings_tab = SettingsTab(container, self.analysis, on_finished=self.run_finished,
                                        on_running=self.running, go_to_load=lambda: self.select(LOAD))
        # Steps that are built get their own page; the others still show their preview.
        self.results_tab = ResultsTab(container, STEPS[RESULTS], go_to=self.select, analysis=self.analysis)
        self.agreement_tab = AgreementTab(container, STEPS[AGREEMENT], go_to=self.select, analysis=self.analysis)
        self.noise_tab = NoiseTab(container, STEPS[NOISE], go_to=self.select, analysis=self.analysis)
        self.local_tab = LocalTab(container, STEPS[LOCAL], go_to=self.select, analysis=self.analysis)
        self.diagnostics_tab = DiagnosticsTab(container, STEPS[DIAGNOSTICS], go_to=self.select, analysis=self.analysis)
        self.export_tab = ExportTab(container, STEPS[EXPORT], go_to=self.select, analysis=self.analysis)
        self.export_tab.current_view = self.export_view
        built: dict[int, ResultPage] = {RESULTS: self.results_tab, AGREEMENT: self.agreement_tab,
                                        NOISE: self.noise_tab, LOCAL: self.local_tab,
                                        DIAGNOSTICS: self.diagnostics_tab, EXPORT: self.export_tab}
        self.previews: list[PreviewPage | ResultPage] = [
            built.get(i) or PreviewPage(container, STEPS[i], go_to=self.select)
            for i in range(FIRST_RESULT_TAB, len(STEPS))
        ]
        self.pages: list[tk.Frame] = [self.load_tab, self.settings_tab, *self.previews]
        for p in self.pages:
            p.grid(row=0, column=0, sticky="nsew")

        self._update_steps()
        self.select(LOAD)

    # Dark bar at the top with the name and the File / Help menus.
    def _header(self) -> None:
        bar = tk.Frame(self.root, bg=style.HEADER, height=52)
        bar.pack(side="top", fill="x")
        bar.pack_propagate(False)
        tk.Label(bar, text="ConcordXAI", font=Fonts.title, fg=style.WHITE, bg=style.HEADER).pack(side="left",
                                                                                                padx=24)
        tk.Label(bar, text="Do SHAP, LIME and permutation importance agree?", font=Fonts.body, fg="#9CA3AF",
                 bg=style.HEADER).pack(side="left")

        # Tk only opens a menu that is a child of its menubutton, so the button is made first.
        button = tk.Menubutton(bar, text="Help", font=Fonts.body, fg=style.WHITE, bg=style.HEADER,
                               activebackground="#374151", activeforeground=style.WHITE, relief="flat",
                               padx=12, pady=6, cursor="hand2")
        self.help_menu = tk.Menu(button, tearoff=False)
        self.help_menu.add_command(label="How to use ConcordXAI", command=lambda: self._show(*HOW_TO))
        self.help_menu.add_command(label="How the methods work", command=lambda: self._show(*METHODS_HELP))
        self.help_menu.add_command(label="What the metrics mean", command=lambda: self._show(*METRICS_HELP))
        self.help_menu.add_separator()
        self.help_menu.add_command(label="About ConcordXAI", command=lambda: self._show(*about()))
        button.configure(menu=self.help_menu)
        button.pack(side="right", padx=(0, 16))

    def _show(self, title: str, text: str) -> None:
        Messagebox.show_info(text, title, parent=self.root)

    def _status_bar(self) -> None:
        bar = tk.Frame(self.root, bg=style.STATUS_BG)
        bar.pack(side="bottom", fill="x")
        tk.Frame(bar, bg=style.BORDER, height=1).pack(side="top", fill="x")
        self.status = tk.Label(bar, text="Load a model and a test dataset to start.", font=Fonts.body,
                               fg=style.TEXT, bg=style.STATUS_BG, anchor="w", padx=24, pady=8)
        self.status.pack(fill="x")

    def select(self, index: int) -> None:
        self.pages[index].tkraise()
        self.steps.set_active(index)

    # A step is ready when what it needs is there: loaded data (Settings, Diagnostics) or a finished run.
    def tab_ready(self, index: int) -> bool:
        needs = STEPS[index].needs
        return {LOADED: self.analysis.loaded, RUN: self.analysis.has_results}.get(needs, True)

    # Recolours the step bar and updates the preview pages after anything changes.
    def _update_steps(self) -> None:
        for i in range(len(TABS)):
            self.steps.set_ready(i, self.tab_ready(i))
        for preview in self.previews:
            preview.update_state(self.analysis.loaded, self.analysis.has_results)
        self.settings_tab.show_needs_load(not self.analysis.loaded)

    # What the result steps show right now, so the export matches the screen.
    def export_view(self) -> ExportView:
        view = ExportView()
        if self.agreement_tab.showing_results:
            view.agreement_metric = self.agreement_tab.metric_key
        if self.noise_tab.showing_results:
            view.noise_metric, view.noise_level = self.noise_tab.metric_key, self.noise_tab.level_key
        if self.local_tab.showing_results and self.local_tab.available:
            view.local_metric = self.local_tab.metric_key
        try:  # a half-typed threshold keeps the default; the Diagnostics step flags it
            view.correlation_threshold = float(self.diagnostics_tab.threshold.get())
        except ValueError:
            pass
        view.correlation_method = COEFFICIENTS[self.diagnostics_tab.coefficient.get()]
        return view

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)

    # New model and data: the old results no longer match.
    def loaded(self) -> None:
        self.settings_tab.refresh()
        self._update_steps()
        self.set_status(f"Loaded {self.analysis.model_path.name} and {self.analysis.test_path.name} · "
                        "choose the settings and press Run.")

    # The inputs changed after a check: forget the loaded data until Check is pressed again.
    def inputs_changed(self) -> None:
        self.analysis.unload()
        self._update_steps()
        self.set_status("The inputs changed. Press Check on the Load step again.")

    # While a run is going, the Load step can be looked at but not changed.
    def running(self, is_running: bool) -> None:
        self.load_tab.set_locked(is_running)
        if is_running:
            self.set_status("Running…")
        elif not self.analysis.has_results:
            self.set_status("No results yet · choose the settings and press Run.")

    def run_finished(self) -> None:
        self._update_steps()
        self.set_status(f"Run finished · {self.analysis.run_description()}")


def run() -> None:
    logger = setup_logging()
    logger.info("Starting ConcordXAI GUI")

    root = ttk.Window(title="ConcordXAI", theme=style.THEME)
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run()