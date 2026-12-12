"""Step 2: choose the methods and settings, then run the explainers in a background thread.

The run happens in a separate thread so the window stays responsive. The thread never touches the
widgets (tkinter does not allow that): it puts messages in a queue, and the window reads the queue
every 100 ms with `after`.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from typing import Callable

import ttkbootstrap as ttk

from concordxai.gui import style
from concordxai.session import METHODS, Analysis, Cancelled, Settings
from concordxai.gui.style import Fonts

METHOD_LABELS = {"shap": "SHAP (Kernel)", "lime": "LIME", "permutation": "Permutation importance"}

# (attribute of Settings, label, hint, highest value allowed in the spinbox)
NUMBER_FIELDS = [
    ("n_seeds", "Seeds", "Runs per method, for the noise baseline", 50),
    ("n_background", "Background size", "Rows SHAP compares against", 10_000),
    ("n_explain", "Rows to explain", "Local explanations (SHAP, LIME)", 10_000),
    ("k", "Top features (k)", "Used by the top-k agreement metrics", 1_000),
    ("n_repeats", "Permutation repeats", "More = less noise, slower", 1_000),
]


class SettingsTab(tk.Frame):
    def __init__(self, parent, analysis: Analysis, on_finished: Callable[[], None],
                 on_running: Callable[[bool], None], go_to_load: Callable[[], None] = lambda: None) -> None:
        super().__init__(parent, bg=style.PAGE)
        self.analysis = analysis
        self.on_finished, self.on_running = on_finished, on_running
        self.messages: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker: threading.Thread | None = None

        self.columnconfigure(0, weight=3, uniform="half")
        self.columnconfigure(1, weight=2, uniform="half")

        # ---- left: the settings ----
        left = style.page(self)
        left.grid(row=0, column=0, sticky="new", padx=(32, 24), pady=28)
        style.heading(left, "Choose methods and settings").pack(anchor="w", pady=(0, 20))

        style.field_label(left, "Methods").pack(anchor="w", pady=(0, 8))
        checks = style.page(left)
        checks.pack(anchor="w", pady=(0, 24))
        self.method_vars = {m: tk.BooleanVar(value=True) for m in METHODS}
        for m in METHODS:
            ttk.Checkbutton(checks, text=METHOD_LABELS[m], variable=self.method_vars[m],
                            command=self._update_count).pack(side="left", padx=(0, 28))

        grid = style.page(left)
        grid.pack(fill="x")
        self.number_vars: dict[str, tk.StringVar] = {}
        self.spinboxes: dict[str, ttk.Spinbox] = {}
        defaults = Settings()
        for i, (name, label, hint, high) in enumerate(NUMBER_FIELDS):
            cell = self._cell(grid, i, label)
            var = tk.StringVar(value=str(getattr(defaults, name)))
            box = ttk.Spinbox(cell, from_=1, to=high, textvariable=var, width=10)
            box.pack(fill="x", pady=(6, 6))
            style.hint(cell, hint, wrap=200).pack(anchor="w")
            self.number_vars[name], self.spinboxes[name] = var, box
        self.number_vars["n_seeds"].trace_add("write", lambda *_: self._update_count())

        cell = self._cell(grid, 5, "Class to explain")  # the sixth cell
        self.class_var = tk.StringVar()
        self.class_box = ttk.Combobox(cell, textvariable=self.class_var, state="readonly", width=10)
        self.class_box.pack(fill="x", pady=(6, 6))
        style.hint(cell, "Probability SHAP and LIME explain", wrap=200).pack(anchor="w")

        self.vary_data_var = tk.BooleanVar(value=defaults.vary_data)
        ttk.Checkbutton(left, text="Vary the data across seeds", variable=self.vary_data_var).pack(
            anchor="w", pady=(4, 2))
        style.hint(left, "Each seed also draws a new background sample and resamples the explained rows "
                         "and the test set, so the noise baseline includes the choice of data. Turn off to "
                         "measure only the explainers' own randomness.", wrap=640).pack(anchor="w", pady=(0, 12))

        style.hint(left, "More seeds, background rows or explained rows give steadier results but take "
                         "longer — SHAP is the slowest step.", wrap=640).pack(anchor="w", pady=(8, 0))

        # ---- right: run and progress ----
        outer, card = style.card(self, padding=24)
        outer.grid(row=0, column=1, sticky="new", padx=(0, 32), pady=28)
        style.hint(card, "THIS RUN").pack(anchor="w")
        self.count = style.text(card, "", font=Fonts.big)
        self.count.pack(anchor="w", pady=(2, 0))
        self.count_detail = style.hint(card, "")
        self.count_detail.pack(anchor="w", pady=(0, 18))

        buttons = tk.Frame(card, bg=style.WHITE)
        buttons.pack(fill="x")

        # Shown above the Run button until a model and data are loaded.
        self.needs_load = tk.Frame(card, bg=style.WHITE)
        style.text(self.needs_load, "Not ready yet · Load a model and data first.", state="muted",
                   font=Fonts.label).pack(anchor="w")
        ttk.Button(self.needs_load, text="Go to 1 Load", bootstyle="outline", command=go_to_load).pack(
            anchor="w", pady=(8, 0))
        self._buttons = buttons
        self.run_button = ttk.Button(buttons, text="Run", bootstyle="primary", command=self.start)
        self.run_button.pack(side="left", fill="x", expand=True, ipady=4)
        self.cancel_button = ttk.Button(buttons, text="Cancel", bootstyle="outline", command=self.cancel,
                                        state="disabled")
        self.cancel_button.pack(side="left", padx=(10, 0), ipady=4)

        self.progress = ttk.Progressbar(card, maximum=100, bootstyle="primary")
        self.progress.pack(fill="x", pady=(20, 6))
        line = tk.Frame(card, bg=style.WHITE)
        line.pack(fill="x")
        self.progress_text = style.text(line, "Not started", state="muted", wrap=330)
        self.progress_text.pack(side="left")
        self.percent = style.text(line, "")
        self.percent.pack(side="right")
        style.hint(card, "The window stays responsive: the run is in a background thread. "
                         "Cancel stops after the current run.", wrap=380).pack(anchor="w", pady=(16, 0))
        self._update_count()

    # Before anything is loaded the settings can be seen, but Run is off and a note points to step 1.
    def show_needs_load(self, needs_load: bool) -> None:
        if needs_load:
            self.needs_load.pack(fill="x", pady=(0, 14), before=self._buttons)
            self.run_button.configure(state="disabled")
        else:
            self.needs_load.pack_forget()
            if not self.running:
                self.run_button.configure(state="normal")

    # A grid cell (3 per row) with a field label on top.
    def _cell(self, grid, index: int, label: str) -> tk.Frame:
        cell = style.page(grid)
        cell.grid(row=index // 3, column=index % 3, sticky="new", padx=(0, 20), pady=(0, 20))
        grid.columnconfigure(index % 3, weight=1, uniform="cell")
        style.field_label(cell, label).pack(anchor="w")
        return cell

    # "9 runs · 3 methods × 3 seeds", updated as the methods and seeds change.
    def _update_count(self) -> None:
        n_methods = sum(v.get() for v in self.method_vars.values())
        seeds = self.number_vars["n_seeds"].get().strip()
        if seeds.isdigit():
            runs = n_methods * int(seeds)
            self.count.configure(text=f"{runs} run{'s' if runs != 1 else ''}")
            self.count_detail.configure(text=f"{n_methods} methods × {seeds} seeds")
        else:
            self.count.configure(text="–")
            self.count_detail.configure(text="Seeds must be a whole number")

    # Called after a new model and data are loaded: fills in the classes and a k that fits the features.
    def refresh(self) -> None:
        defaults = self.analysis.default_settings()
        classes = [str(c) for c in self.analysis.classes]
        self.class_box.configure(values=classes)
        self.class_var.set(classes[defaults.class_index] if classes else "")
        n_features = len(self.analysis.feature_names)
        self.spinboxes["k"].configure(to=max(n_features, 1))
        self.number_vars["k"].set(str(defaults.k))
        self.progress.configure(value=0)
        style.set_text(self.progress_text, "Not started", "muted")
        self.percent.configure(text="")

    # Reads the widgets into a Settings object. Raises ValueError with a message for the user.
    def read_settings(self) -> Settings:
        values = {}
        for name, label, _, _ in NUMBER_FIELDS:
            text = self.number_vars[name].get().strip()
            if not text.isdigit():
                raise ValueError(f"{label} must be a whole number.")
            values[name] = int(text)
        classes = [str(c) for c in self.analysis.classes]
        class_index = classes.index(self.class_var.get()) if self.class_var.get() in classes else -1
        settings = Settings(methods=[m for m in METHODS if self.method_vars[m].get()], class_index=class_index,
                            vary_data=self.vary_data_var.get(), **values)
        settings.check(len(self.analysis.feature_names), len(classes))
        return settings

    def start(self) -> None:
        try:
            settings = self.read_settings()
        except ValueError as e:
            style.set_text(self.progress_text, str(e), "danger")
            return
        self._set_running(True)
        self.cancel_event.clear()
        self.worker = threading.Thread(target=self._work, args=(settings,), daemon=True)
        self.worker.start()
        self.after(100, self._poll)

    def cancel(self) -> None:
        self.cancel_event.set()
        self.cancel_button.configure(state="disabled")
        style.set_text(self.progress_text, "Stopping after the current run…", "warning")

    # Runs in the background thread: only talks to the window through the queue.
    def _work(self, settings: Settings) -> None:
        try:
            self.analysis.run(settings, progress=lambda done, total, text: self.messages.put(
                ("progress", done, total, text)), cancelled=self.cancel_event.is_set)
            self.messages.put(("done",))
        except Cancelled:
            self.messages.put(("cancelled",))
        except Exception as e:  # any problem in an explainer is shown instead of killing the thread silently
            self.messages.put(("error", f"{type(e).__name__}: {e}"))

    # Runs in the window's thread: applies the messages from the queue to the widgets.
    def _poll(self) -> None:
        finished = False
        while not self.messages.empty():
            kind, *rest = self.messages.get()
            if kind == "progress":
                done, total, text = rest
                self.progress.configure(value=100 * done / total)
                if not self.cancel_event.is_set():
                    style.set_text(self.progress_text, text)
                self.percent.configure(text=f"{100 * done / total:.0f}%")
            elif kind == "done":
                finished = True
                style.set_text(self.progress_text, f"Finished · {self.analysis.run_description()}", "success")
                self._set_running(False)
                self.on_finished()
            elif kind == "cancelled":
                finished = True
                style.set_text(self.progress_text, "Cancelled. The previous results (if any) are kept.",
                               "warning")
                self._set_running(False)
            elif kind == "error":
                finished = True
                style.set_text(self.progress_text, rest[0], "danger")
                self._set_running(False)
        if not finished:
            self.after(100, self._poll)

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def _set_running(self, running: bool) -> None:
        self.run_button.configure(state="disabled" if running else "normal")
        self.cancel_button.configure(state="normal" if running else "disabled")
        if running:
            self.progress.configure(value=0)
            self.percent.configure(text="0%")
            style.set_text(self.progress_text, "Starting…")
        self.on_running(running)