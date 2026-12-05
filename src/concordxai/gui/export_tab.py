"""Step 8: save the analysis to a folder.

    PDF report         report.pdf (summary, tables, figures)
    Tables (CSV)       explanations, global importance, results, agreement, noise baseline, diagnostics
    Figures (PNG)      figures/*.png, the same plots as the report
    Metadata (JSON)    settings, package versions and fingerprints of the input files
    Python script      analysis.py, which re-runs this analysis without the GUI (script_export.py)

The figures and the report follow what the other steps show (the metric, level and threshold chosen
there): app.py sets `current_view` to a function that reads them. The CSV tables hold every metric.
"""

from __future__ import annotations

import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from typing import Callable

import ttkbootstrap as ttk

from concordxai.gui import style
from concordxai.gui.steps import ResultPage
from concordxai.report import ExportView, export_all

OUTPUTS = [
    ("pdf", "PDF report", "Summary, tables and figures in one file — ready to print or attach"),
    ("tables", "Tables (CSV)", "Explanations, importance, agreement, noise baseline and diagnostics — every metric"),
    ("figures", "Figures (PNG)", "The plots as shown in the steps, as separate images"),
    ("meta", "Metadata (JSON)", "Settings, package versions and fingerprints of the input files"),
    ("script", "Python script (.py)", "analysis.py: re-runs this analysis and saves its results, no GUI needed"),
]


class ExportTab(ResultPage):
    # What the other steps show; replaced by app.py. The default is the steps' own defaults.
    current_view: Callable[[], ExportView] = staticmethod(ExportView)

    def build(self, content: tk.Frame) -> None:
        body = style.page(content)
        body.pack(anchor="nw", fill="x", padx=32, pady=28)
        style.heading(body, self.step.title).pack(anchor="w")
        style.hint(body, "The figures and the report show the metric, level and threshold chosen in the "
                         "other steps. The CSV tables have every metric.").pack(anchor="w", pady=(4, 20))

        outer, card = style.card(body, padding=20)
        outer.pack(anchor="w", fill="x")
        self.choices: dict[str, tk.BooleanVar] = {}
        for key, name, description in OUTPUTS:
            var = tk.BooleanVar(value=True)
            self.choices[key] = var
            row = tk.Frame(card, bg=style.WHITE)
            row.pack(anchor="w", fill="x", pady=4)
            ttk.Checkbutton(row, text=name, variable=var).pack(side="left")
            style.hint(row, f"  {description}").pack(side="left")

        style.field_label(body, "Output folder").pack(anchor="w", pady=(20, 6))
        folder_row = style.page(body)
        folder_row.pack(anchor="w", fill="x")
        self.folder = tk.StringVar()
        ttk.Entry(folder_row, textvariable=self.folder, width=70).pack(side="left")
        ttk.Button(folder_row, text="Browse…", bootstyle="outline", command=self.browse).pack(side="left", padx=8)

        actions = style.page(body)
        actions.pack(anchor="w", pady=(20, 0))
        ttk.Button(actions, text="Export", command=self.export).pack(side="left")
        self.open_button = ttk.Button(actions, text="Open folder", bootstyle="outline", command=self.open_folder)

        self.status = style.text(body, "", wrap=900)
        self.status.pack(anchor="w", pady=(14, 0))

    def refresh(self) -> None:
        # Default folder: next to the test data, so the results stay with the data they describe.
        if not self.folder.get() and self.analysis.test_path is not None:
            self.folder.set(str(self.analysis.test_path.parent / "concordxai_results"))
        style.set_text(self.status, "")
        self.open_button.pack_forget()

    def browse(self) -> None:
        chosen = filedialog.askdirectory(title="Choose the output folder", mustexist=False)
        if chosen:
            self.folder.set(chosen)

    def export(self) -> None:
        folder = self.folder.get().strip()
        chosen = {key: var.get() for key, var in self.choices.items()}
        if not folder:
            style.set_text(self.status, "Choose an output folder first.", "danger")
            return
        if not any(chosen.values()):
            style.set_text(self.status, "Tick at least one thing to save.", "danger")
            return
        style.set_text(self.status, "Saving…", "muted")
        self.update_idletasks()
        try:
            written = export_all(self.analysis, folder, view=self.current_view(), **chosen)
        except (OSError, ValueError) as e:
            style.set_text(self.status, f"Could not save: {e}", "danger")
            return
        self.written = written
        style.set_text(self.status, f"✓ Saved {len(written)} files to {Path(folder).resolve()}", "success")
        if hasattr(os, "startfile"):  # only Windows can open a folder this way
            self.open_button.pack(side="left", padx=8)

    def open_folder(self) -> None:
        os.startfile(Path(self.folder.get()))  # opens the output folder in Windows Explorer