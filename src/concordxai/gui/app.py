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
from concordxai.recording import WorkflowRecorder
from concordxai.script_export import export_script

TABS = NAMES  # "1 Load", "2 Settings", ...
FIRST_RESULT_TAB = 2
RESULTS, AGREEMENT, NOISE, LOCAL, DIAGNOSTICS, EXPORT = 2, 3, 4, 5, 6, 7


# Texts of the Help menu: (window title, text).
HOW_TO = ("How to use ConcordXAI", """\
1 Load — choose your trained scikit-learn model (.joblib / .pkl), a test CSV with the labels and, \
optionally, the training CSV. Pick the label column and press Check.
2 Settings — choose the methods and settings, then Run. The window stays usable while it runs.
3 Results — what each method says on its own.
4 Agreement — how far the methods agree on the ranking of the features.
5 Noise — whether that disagreement is bigger than each method's own seed-to-seed noise.
6 Local — SHAP vs LIME for one explained row at a time.
7 Diagnostics — correlated features and model performance (available right after Check).
8 Export — save a PDF report, CSV tables, figures and metadata.""")

METRICS_HELP = ("What the metrics mean", """\
All metrics go from 0 (no agreement) to 1 (full agreement); rank correlation goes from -1 to 1.
k = the number of top features compared (set on 2 Settings).

Feature agreement — share of the top-k features that both methods pick.
Rank agreement — share of the top-k positions where both methods put the same feature.
Sign agreement — share of the top-k features picked by both with the same sign (rows only).
Signed rank agreement — same position and same sign (rows only).
Rank correlation — Spearman correlation between the ranks of all features.
Pairwise rank agreement — share of feature pairs that both methods order the same way.

Noise floor — mean - 2 x std of the noisier method's agreement with itself across seeds. \
Agreement between two methods below it is disagreement beyond seed noise.""")


def about() -> tuple[str, str]:
    return ("About ConcordXAI", f"ConcordXAI {__version__}\n\nMeasures how much SHAP, LIME and permutation "
            "importance agree when they explain the same model, and whether their disagreement is bigger "
            "than seed noise.")

class App:
    def __init__(self, root: ttk.Window) -> None:
        self.root = root
        self.analysis = Analysis()
        self.recorder = WorkflowRecorder()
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
        self.help_menu.add_command(label="What the metrics mean", command=lambda: self._show(*METRICS_HELP))
        self.help_menu.add_separator()
        self.help_menu.add_command(label="About ConcordXAI", command=lambda: self._show(*about()))
        record_button = tk.Menubutton(
            bar,
            text="Recording",
            font=Fonts.body,
            fg=style.WHITE,
            bg=style.HEADER,
            activebackground="#374151",
            activeforeground=style.WHITE,
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        )

        self.record_menu = tk.Menu(record_button, tearoff=False)
        self.record_menu.add_command(
            label="Start Recording",
            command=self.start_recording,
        )
        self.record_menu.add_command(
            label="Stop Recording",
            command=self.stop_recording,
        )
        self.record_menu.add_separator()
        self.record_menu.add_command(
            label="Export Python Script",
            command=self.export_recording,
        )
        self.record_menu.add_command(
            label="Clear Recording",
            command=self.clear_recording,
        )

        record_button.configure(menu=self.record_menu)
        record_button.pack(side="right", padx=(0, 8))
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
    
    def start_recording(self) -> None:
        self.recorder.start()
        self.set_status("Recording started.")

    def stop_recording(self) -> None:
        self.recorder.stop()
        count = len(self.recorder.get_events())
        self.set_status(f"Recording stopped. {count} operations recorded.")

    def export_recording(self) -> None:
        if not self.recorder.get_events():
            Messagebox.show_warning(
                "There are no recorded operations to export.",
                "Empty Recording",
                parent=self.root,
            )
            return

        from tkinter import filedialog

        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export Recorded Workflow",
            defaultextension=".py",
            filetypes=[("Python files", "*.py")],
            initialfile="concordxai_workflow.py",
        )

        if not path:
            return

        try:
            export_script(self.recorder.get_events(), path)
            self.set_status("Python workflow script exported successfully.")
            Messagebox.show_info(
                "Your recorded workflow was exported successfully.",
                "Export Complete",
                parent=self.root,
            )
        except (OSError, ValueError) as exc:
            Messagebox.show_error(
                str(exc),
                "Export Failed",
                parent=self.root,
            )

    def clear_recording(self) -> None:
        self.recorder.clear()
        self.set_status("Recording cleared.")


    # New model and data: the old results no longer match.
    def loaded(self) -> None:
        self.recorder.record(
            "load",
            model_path=str(self.analysis.model_path),
            test_path=str(self.analysis.test_path),
            train_path=str(self.analysis.train_path) if self.analysis.train_path else None,
            target=self.analysis.target,
        )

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
        settings = self.analysis.settings

        self.recorder.record(
            "run",
            methods=list(settings.methods),
            n_seeds=settings.n_seeds,
            n_background=settings.n_background,
            n_explain=settings.n_explain,
            k=settings.k,
            n_repeats=settings.n_repeats,
            class_index=settings.class_index,
        )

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
