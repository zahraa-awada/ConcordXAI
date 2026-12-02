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
from concordxai.gui import style
from concordxai.gui.agreement_tab import AgreementTab
from concordxai.gui.diagnostics_tab import DiagnosticsTab
from concordxai.gui.export_tab import ExportTab
from concordxai.gui.load_tab import LoadTab
from concordxai.gui.local_tab import LocalTab
from concordxai.gui.noise_tab import NoiseTab
from concordxai.gui.results_tab import ResultsTab
from concordxai.session import Analysis
from concordxai.gui.settings_tab import SettingsTab
from concordxai.gui.steps import LOAD, LOADED, NAMES, RUN, SETTINGS, STEPS, PreviewPage, ResultPage
from concordxai.gui.style import Fonts

TABS = NAMES  # "1 Load", "2 Settings", ...
FIRST_RESULT_TAB = 2
RESULTS, AGREEMENT, NOISE, LOCAL, DIAGNOSTICS, EXPORT = 2, 3, 4, 5, 6, 7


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

        help_menu = tk.Menu(bar, tearoff=False)
        help_menu.add_command(label="About ConcordXAI", command=self._about)
        file_menu = tk.Menu(bar, tearoff=False)
        file_menu.add_command(label="Quit", command=self.root.destroy)
        for name, menu in [("Help", help_menu), ("File", file_menu)]:
            button = tk.Menubutton(bar, text=name, menu=menu, font=Fonts.body, fg=style.WHITE, bg=style.HEADER,
                                   activebackground="#374151", activeforeground=style.WHITE, relief="flat",
                                   padx=12, pady=6, cursor="hand2")
            button.pack(side="right", padx=(0, 8) if name == "File" else (0, 16))

    def _about(self) -> None:
        Messagebox.show_info(
            f"ConcordXAI {__version__}\n\nMeasures how much SHAP, LIME and permutation importance agree "
            "when they explain the same model, and whether their disagreement is bigger than seed noise.",
            "About", parent=self.root)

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
    root = ttk.Window(title="ConcordXAI", theme=style.THEME)
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run()