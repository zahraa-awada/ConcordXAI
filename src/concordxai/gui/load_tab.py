"""Step 1: choose the model, the test data, the optional training data and the label column, then check them."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from typing import Callable

import ttkbootstrap as ttk

from concordxai.gui import style
from concordxai.session import Analysis
from concordxai.gui.style import Fonts
from concordxai.io.loading import guess_label_column, read_columns

MODEL_FILES = [("Model files", "*.joblib *.pkl *.pickle"), ("All files", "*.*")]
CSV_FILES = [("CSV files", "*.csv"), ("All files", "*.*")]
ERRORS = (ValueError, TypeError, FileNotFoundError, OSError)


class LoadTab(tk.Frame):
    def __init__(self, parent, analysis: Analysis, on_loaded: Callable[[], None],
                 on_changed: Callable[[], None], on_next: Callable[[], None]) -> None:
        super().__init__(parent, bg=style.PAGE)
        self.analysis = analysis
        self.on_loaded, self.on_changed = on_loaded, on_changed

        self.model_path = tk.StringVar()
        self.test_path = tk.StringVar()
        self.train_path = tk.StringVar()
        self.label = tk.StringVar()
        self.inputs: list[ttk.Widget] = []  # everything set_locked() turns off during a run

        self.columnconfigure(0, weight=3, uniform="half")
        self.columnconfigure(1, weight=2, uniform="half")

        # ---- left: the inputs ----
        left = style.page(self)
        left.grid(row=0, column=0, sticky="new", padx=(32, 24), pady=28)
        style.heading(left, "Load your model and data").pack(anchor="w", pady=(0, 20))
        self._file_row(left, "Trained model (.joblib / .pkl)", self.model_path, MODEL_FILES)
        self._file_row(left, "Test data (CSV, with labels) — required", self.test_path, CSV_FILES)
        self._file_row(left, "Training data (CSV) — optional, better background for SHAP and LIME",
                       self.train_path, CSV_FILES)

        style.field_label(left, "Label column").pack(anchor="w", pady=(0, 6))
        self.label_box = ttk.Combobox(left, textvariable=self.label, state="readonly", width=32)
        self.label_box.pack(anchor="w")
        style.hint(left, "Pre-selected: a column named target, label, class or y — else the last column.").pack(
            anchor="w", pady=(6, 24))

        buttons = style.page(left)
        buttons.pack(anchor="w")
        self.check_button = ttk.Button(buttons, text="Check", bootstyle="primary", command=self.check, width=10)
        self.check_button.pack(side="left")
        self.next_button = ttk.Button(buttons, text="Next: Settings  →", bootstyle="outline", command=on_next,
                                      state="disabled")
        self.next_button.pack(side="left", padx=(10, 0))
        self.inputs += [self.label_box, self.check_button]
        self.lock_note = style.hint(left, "")
        self.lock_note.pack(anchor="w", pady=(12, 0))

        # ---- right: the result of the check ----
        outer, self.result = style.card(self)
        outer.grid(row=0, column=1, sticky="new", padx=(0, 32), pady=28)
        self.result_title = style.text(self.result, "Choose the files, then press Check.", state="muted",
                                       font=Fonts.card_title, wrap=400)
        self.result_title.pack(anchor="w")
        self.result_body = tk.Frame(self.result, bg=style.WHITE)
        self.result_body.pack(fill="x")

        self.test_path.trace_add("write", lambda *_: self._fill_label_columns())
        for var in (self.model_path, self.test_path, self.train_path, self.label):
            var.trace_add("write", lambda *_: self._inputs_changed())

    # A label, a text field with the path, and a Browse button.
    def _file_row(self, parent, label: str, var: tk.StringVar, filetypes) -> None:
        style.field_label(parent, label).pack(anchor="w", pady=(0, 6))
        row = style.page(parent)
        row.pack(fill="x", pady=(0, 18))
        entry = ttk.Entry(row, textvariable=var)
        entry.pack(side="left", fill="x", expand=True, ipady=2)
        # Long paths: scroll to the end so the file name stays visible.
        var.trace_add("write", lambda *_: entry.after_idle(lambda: entry.xview_moveto(1)))

        def browse() -> None:
            path = filedialog.askopenfilename(parent=self, filetypes=filetypes)
            if path:
                var.set(path)
        button = ttk.Button(row, text="Browse…", bootstyle="outline", command=browse)
        button.pack(side="left", padx=(10, 0))
        self.inputs += [entry, button]

    # During a run the inputs can be seen but not changed (the run uses the loaded data).
    def set_locked(self, locked: bool) -> None:
        for widget in self.inputs:
            if widget is self.label_box:
                widget.configure(state="disabled" if locked else "readonly")
            else:
                widget.configure(state="disabled" if locked else "normal")
        self.lock_note.configure(text="Locked while the analysis is running." if locked else "")

    @property
    def locked(self) -> bool:
        return str(self.check_button.cget("state")) == "disabled"

    # When a readable test CSV is chosen, list its columns and pre-select the likely label.
    def _fill_label_columns(self) -> None:
        path = Path(self.test_path.get().strip())
        try:
            columns = read_columns(path) if path.suffix.lower() == ".csv" and path.is_file() else []
        except Exception:  # half-typed path or unreadable file: just leave the list empty
            columns = []
        self.label_box.configure(values=columns)
        self.label.set(guess_label_column(columns) if columns else "")

    # The four inputs as they are now, to compare with the ones that passed the check.
    def _current_inputs(self) -> tuple[str, str, str, str]:
        return (self.model_path.get().strip(), self.test_path.get().strip(), self.train_path.get().strip(),
                self.label.get())

    # Any real change after a check makes the check out of date. A variable written again with the
    # same value (Tk can do this, e.g. when widgets are unlocked after a run) changes nothing.
    def _inputs_changed(self) -> None:
        if self._current_inputs() == getattr(self, "checked_inputs", None):
            return
        if str(self.next_button.cget("state")) != "disabled":
            self.next_button.configure(state="disabled")
            self._clear_result()
            style.set_text(self.result_title, "The inputs changed. Press Check again.", "warning")
            self.on_changed()

    def check(self) -> None:
        model, test = self.model_path.get().strip(), self.test_path.get().strip()
        train, label = self.train_path.get().strip(), self.label.get()
        if not model or not test:
            self._show_error("Choose a model file and a test data file.")
            return
        if not label:
            self._show_error("Choose the label column.")
            return
        try:
            self.analysis.load(model, test, label, train or None)
        except ERRORS as e:
            self._show_error(str(e))
            return
        self.checked_inputs = self._current_inputs()
        self._show_summary()
        self.next_button.configure(state="normal")
        self.on_loaded()

    def _clear_result(self) -> None:
        for child in self.result_body.winfo_children():
            child.destroy()

    def _show_error(self, message: str) -> None:
        self._clear_result()
        style.set_text(self.result_title, f"✗ {message}", "danger")
        self.next_button.configure(state="disabled")

    def _show_summary(self) -> None:
        self._clear_result()
        style.set_text(self.result_title, "✓ Model and data are compatible", "success")
        body = self.result_body
        style.info_table(body, self.analysis.summary()).pack(fill="x", pady=(14, 0))

        style.field_label(body, "Model performance (test data)").pack(anchor="w", pady=(18, 8))
        p = self.analysis.performance
        style.info_table(body, {name.replace("_", " ").capitalize(): f"{value:.3f}"
                                for name, value in p.items()}).pack(fill="x")

        if p["accuracy"] <= p["majority_baseline"] + 0.05:
            note, state = ("Barely above the majority baseline: the model learned little, so its explanations "
                           "(agreeing or not) say little about the data."), "warning"
        else:
            note, state = ("Well above the majority baseline, so the explanations describe a model that "
                           "learned from its features."), "muted"
        style.text(body, note, state=state, wrap=400).pack(anchor="w", pady=(14, 0))