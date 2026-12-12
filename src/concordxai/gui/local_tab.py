"""Step 6: SHAP vs LIME, one explained row at a time.

Left: the chosen row, SHAP and LIME side by side (plot_local_comparison), with the model's prediction.
Right: the six agreement metrics for that row, then how one metric is spread over all explained rows
(plot_local_agreement), with the threshold from the local noise baseline (step 5) as a dashed line.

Values are each method's mean over the seeds. Needs both SHAP and LIME in the run
(permutation importance has no per-row explanation).
"""

from __future__ import annotations

import tkinter as tk
from functools import partial

import numpy as np
import ttkbootstrap as ttk

from concordxai.core.explanation import Explanation
from concordxai.core.plots import plot_local_agreement, plot_local_comparison
from concordxai.core.stability import min_effect_for, noise_baseline
from concordxai.gui import style
from concordxai.gui.agreement_tab import METRIC_NAMES
from concordxai.gui.steps import ResultPage
from concordxai.gui.style import Fonts
from concordxai.io.export import ALL_FEATURE_METRICS, TOP_K_METRICS, metrics_for


# One local explanation per method: its values averaged over the seeds.
def mean_local(runs: list[Explanation]) -> Explanation:
    return Explanation(method=runs[0].method, values=np.mean([r.values for r in runs], axis=0),
                       feature_names=runs[0].feature_names, signed=True)


class LocalTab(ResultPage):
    def build(self, content: tk.Frame) -> None:
        content.columnconfigure(0, weight=1, uniform="cols")
        content.columnconfigure(1, weight=1, uniform="cols")
        content.rowconfigure(2, weight=1)

        top = style.page(content)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=32, pady=(28, 12))
        style.heading(top, self.step.title).pack(anchor="w")
        style.hint(top, "Each method's values are averaged over the seeds. Agreement is computed row by row.").pack(
            anchor="w", pady=(4, 0))
        # Shown instead of the content when the run has no SHAP or no LIME.
        self.missing = style.text(top, "", state="warning")

        # ---- row picker ----
        self.controls = style.page(content)
        self.controls.grid(row=1, column=0, columnspan=2, sticky="ew", padx=32, pady=(0, 8))
        self.previous = ttk.Button(self.controls, text="← Previous", bootstyle="outline",
                                   command=lambda: self.step_row(-1))
        self.previous.pack(side="left")
        self.row = tk.StringVar()
        self.row_box = ttk.Combobox(self.controls, textvariable=self.row, state="readonly", width=16)
        self.row_box.pack(side="left", padx=6)
        self.row_box.bind("<<ComboboxSelected>>", lambda _e: self.draw_row())
        self.next = ttk.Button(self.controls, text="Next →", bootstyle="outline",
                               command=lambda: self.step_row(1))
        self.next.pack(side="left")
        self.prediction = style.hint(self.controls, "")
        self.prediction.pack(side="left", padx=(16, 0))

        # ---- left: the row, SHAP vs LIME ----
        self.left = style.page(content)
        self.left.grid(row=2, column=0, sticky="nsew", padx=(32, 12), pady=(0, 24))
        self.row_figure = style.FigureView(self.left)
        self.row_figure.pack(fill="both", expand=True)

        # ---- right: six numbers for this row, then the spread over all rows ----
        self.right = style.page(content)
        self.right.grid(row=2, column=1, sticky="nsew", padx=(12, 32), pady=(0, 24))
        self.metrics_title = style.field_label(self.right, "")
        self.metrics_title.pack(anchor="w", pady=(0, 6))
        grid = style.page(self.right)
        grid.pack(fill="x")
        self.metric_values: dict[str, tk.Label] = {}
        for i, name in enumerate(metrics_for("local")):
            grid.columnconfigure(i % 3, weight=1, uniform="metric")
            outer, card = style.card(grid, padding=8)
            outer.grid(row=i // 3, column=i % 3, sticky="ew", padx=3, pady=3)
            value = tk.Label(card, text="", font=Fonts.title, fg=style.TEXT, bg=style.WHITE, anchor="w")
            value.pack(anchor="w")
            style.hint(card, METRIC_NAMES[name]).pack(anchor="w")
            self.metric_values[name] = value

        controls = style.page(self.right)
        controls.pack(fill="x", pady=(14, 6))
        style.field_label(controls, "Across all rows").pack(side="left")
        self.metric = tk.StringVar()
        self.metric_box = ttk.Combobox(controls, textvariable=self.metric, state="readonly", width=28)
        self.metric_box.pack(side="left", padx=(8, 0))
        self.metric_box.bind("<<ComboboxSelected>>", lambda _e: self.draw_spread())
        self.spread_figure = style.FigureView(self.right)
        self.spread_figure.pack(fill="both", expand=True)

    @property
    def available(self) -> bool:
        return {"shap", "lime"} <= set(self.analysis.runs)

    def refresh(self) -> None:
        if not self.available:
            style.set_text(self.missing, "This step needs both SHAP and LIME in the run. "
                                         "Choose both on 2 Settings and press Run again.", "warning")
            self.missing.pack(anchor="w", pady=(12, 0))
            for part in (self.controls, self.left, self.right):
                part.grid_remove()
            return
        self.missing.pack_forget()
        for part in (self.controls, self.left, self.right):
            part.grid()

        runs = self.analysis.runs
        self.shap, self.lime = mean_local(runs["shap"]), mean_local(runs["lime"])
        n_rows = len(self.shap.values)
        self.row_box.configure(values=[f"Row {i} of {n_rows}" for i in range(n_rows)])
        self.row_box.current(0)

        k = self.analysis.settings.k
        labels = [self._label(m) for m in metrics_for("local")]
        self.metric_box.configure(values=labels)
        self.metric.set(self._label("feature_agreement"))
        self.metrics_title.configure(text=f"Agreement for this row (top-k metrics use k = {k})")
        self.draw_row()
        self.draw_spread()

    def _label(self, metric: str) -> str:
        k = self.analysis.settings.k
        return f"{METRIC_NAMES[metric]} (k = {k})" if metric in TOP_K_METRICS else METRIC_NAMES[metric]

    def _metric(self, name: str):
        if name in TOP_K_METRICS:
            return partial(TOP_K_METRICS[name], k=self.analysis.settings.k)
        return ALL_FEATURE_METRICS[name]

    @property
    def row_index(self) -> int:
        return self.row_box.current()

    def step_row(self, change: int) -> None:
        new = self.row_index + change
        if 0 <= new < len(self.shap.values):
            self.row_box.current(new)
            self.draw_row()

    # The chosen row: the plot, the model's prediction, and the six numbers.
    def draw_row(self) -> None:
        i = self.row_index
        self.row_figure.show(plot_local_comparison(self.analysis.runs["shap"], self.analysis.runs["lime"], i))

        X_explain, c = self.analysis.data["X_explain"], self.analysis.settings.class_index
        probability = self.analysis.model.predict_proba(X_explain.iloc[[i]])[0, c]
        label = self.analysis.classes[c]
        self.prediction.configure(text=f"Predicted probability of class {label}: {probability:.2f}")

        for name, value in self.metric_values.items():
            value.configure(text=f"{self._metric(name)(self.shap.values[i], self.lime.values[i]):.2f}")

    # The metric key of the label chosen in the "Across all rows" box.
    @property
    def metric_key(self) -> str:
        return {self._label(m): m for m in metrics_for("local")}[self.metric.get()]

    # How the chosen metric is spread over all rows, with the threshold from the local noise baseline.
    def draw_spread(self) -> None:
        key = self.metric_key
        metric = self._metric(key)
        runs = self.analysis.runs
        floor = noise_baseline(runs["shap"], runs["lime"], metric, "local",
                               min_effect=min_effect_for(key, self.analysis.settings.k)).threshold
        self.spread_figure.show(plot_local_agreement(self.shap, self.lime, metric, self._label(key), floor))