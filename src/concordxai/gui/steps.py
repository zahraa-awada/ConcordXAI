"""The eight steps of the window, what each one needs, and the preview page shown before a step has data.

Every step can be opened at any time, so the user sees the whole analysis ahead of them.
A step that is not ready shows what it will contain and what it is waiting for.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from typing import Callable

import ttkbootstrap as ttk

from concordxai.gui import style
from concordxai.gui.style import Fonts

# What a step needs before it can show anything.
NOTHING, LOADED, RUN = "nothing", "loaded", "run"


@dataclass(frozen=True)
class Step:
    name: str           # shown in the step bar
    title: str          # heading of the page
    needs: str          # NOTHING, LOADED or RUN
    contents: tuple[str, ...] = ()  # what the page will show, for the preview


STEPS = [
    Step("1 Load", "Load your model and data", NOTHING),
    Step("2 Settings", "Choose methods and settings", LOADED),
    Step("3 Results", "What each method says", RUN, (
        "Global importance of every feature for each method, and its rank (1 = most important).",
        "A bar chart per method, with error bars showing how much the result changes across seeds.",
        "The SHAP summary (beeswarm): one dot per explained row and feature.",
        "The explanation of one chosen row: which features pushed the prediction up or down.",
    )),
    Step("4 Agreement", "How far the methods agree", RUN, (
        "The rank of each feature for every method — a long line means the methods disagree on it.",
        "A heatmap of each agreement metric for every pair of methods.",
        "A table of the agreement metrics (feature, rank, rank correlation, pairwise) for each pair.",
    )),
    Step("5 Noise", "Is the disagreement real, or just seed noise?", RUN, (
        "Each method compared with itself across seeds: how much it varies on its own.",
        "The methods compared with each other, next to that noise.",
        "A verdict for every pair: beyond noise, beyond noise but small, or within noise.",
    )),
    Step("6 Local", "SHAP vs LIME, one row at a time", RUN, (
        "SHAP and LIME side by side for one explained row.",
        "The six agreement metrics for that row.",
        "How the agreement is spread across all explained rows.",
        "Needs both SHAP and LIME in the run.",
    )),
    Step("7 Diagnostics", "Possible causes of disagreement", LOADED, (
        "Pairs of strongly correlated features — methods often split the credit between them.",
        "The model's performance next to the majority baseline: a weak model gives weak explanations.",
    )),
    Step("8 Export", "Save the analysis", RUN, (
        "Tables (CSV) and plots (PNG / PDF) of every step.",
        "A metadata file with the settings, package versions and file fingerprints.",
    )),
]
NAMES = [s.name for s in STEPS]
LOAD, SETTINGS = 0, 1
WAITING_FOR = {LOADED: ("Load a model and data first.", LOAD, "Go to 1 Load"),
               RUN: ("Run the analysis first.", SETTINGS, "Go to 2 Settings")}


# Shown for a step that has no data yet (and, until they are built, for the result steps).
class PreviewPage(tk.Frame):
    def __init__(self, parent, step: Step, go_to: Callable[[int], None]) -> None:
        super().__init__(parent, bg=style.PAGE)
        self.step, self.go_to = step, go_to
        body = style.page(self)
        body.pack(anchor="nw", padx=32, pady=28, fill="x")
        style.heading(body, step.title).pack(anchor="w", pady=(0, 20))

        outer, card = style.card(body, padding=24)
        outer.pack(anchor="w", fill="x", ipadx=0)
        style.hint(card, "WHAT YOU WILL SEE HERE").pack(anchor="w", pady=(0, 10))
        for line in step.contents:
            row = tk.Frame(card, bg=style.WHITE)
            row.pack(anchor="w", fill="x", pady=3)
            tk.Label(row, text="•", font=Fonts.body, fg=style.PRIMARY, bg=style.WHITE).pack(side="left", anchor="n")
            style.text(row, line, wrap=760).pack(side="left", padx=(8, 0))

        footer = tk.Frame(card, bg=style.WHITE)
        footer.pack(anchor="w", fill="x", pady=(20, 0))
        self.status = style.text(footer, "", font=Fonts.label)
        self.status.pack(side="left")
        self.button = ttk.Button(footer, bootstyle="outline")
        self.button.pack(side="left", padx=(16, 0))

    # Shows what the step is waiting for, or that it is ready.
    def update_state(self, loaded: bool, has_run: bool) -> None:
        ready = {NOTHING: True, LOADED: loaded, RUN: has_run}[self.step.needs]
        if ready:
            style.set_text(self.status, "✓ Ready — this view is still being built.", "success")
            self.button.pack_forget()
            return
        needs = RUN if self.step.needs == RUN and loaded else LOADED
        message, target, label = WAITING_FOR[needs]
        style.set_text(self.status, f"Not ready yet · {message}", "muted")
        self.button.configure(text=label, command=lambda: self.go_to(target))
        self.button.pack(side="left", padx=(16, 0))


# Base for a step that shows results. Until its data is there it shows the step's PreviewPage;
# once ready it shows its own content. Subclasses build the content in `build()` and redraw it
# in `refresh()`, which is called only when a new run (or new data) arrives.
class ResultPage(tk.Frame):
    def __init__(self, parent, step: Step, go_to: Callable[[int], None], analysis) -> None:
        super().__init__(parent, bg=style.PAGE)
        self.step, self.analysis = step, analysis
        self.preview = PreviewPage(self, step, go_to)
        self.status = self.preview.status  # what the step is waiting for (also read by the tests)
        self.content = style.page(self)
        self.build(self.content)
        self._shown = None  # the runs (or data) drawn last, so a redraw happens only when they change
        self.preview.pack(fill="both", expand=True)

    def build(self, content: tk.Frame) -> None:
        raise NotImplementedError

    def refresh(self) -> None:
        raise NotImplementedError

    @property
    def showing_results(self) -> bool:
        return self.content.winfo_manager() != ""

    # Same signature as PreviewPage.update_state, so app.py treats both kinds of page alike.
    def update_state(self, loaded: bool, has_run: bool) -> None:
        ready = {NOTHING: True, LOADED: loaded, RUN: has_run}[self.step.needs]
        if not ready:
            self._shown = None
            self.content.pack_forget()
            self.preview.update_state(loaded, has_run)
            self.preview.pack(fill="both", expand=True)
            return
        source = self.analysis.runs if self.step.needs == RUN else self.analysis.X
        if self._shown is not source:
            self.refresh()
            self._shown = source
        self.preview.pack_forget()
        self.content.pack(fill="both", expand=True)