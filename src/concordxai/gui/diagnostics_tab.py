"""Step 7: possible causes of disagreement. Needs only the loaded data, not a run.

Left: pairs of strongly correlated features (correlated_pairs) — methods often split or hide the
credit of such features, permutation importance above all.
Right: the model's performance next to the majority baseline — a weak model gives weak explanations.
"""

from __future__ import annotations

import tkinter as tk

import ttkbootstrap as ttk

from concordxai.core.diagnostics import correlated_pairs
from concordxai.gui import style
from concordxai.gui.steps import ResultPage
from concordxai.io.export import correlated_pairs_table, performance_table

COEFFICIENTS = {"Pearson": "pearson", "Spearman": "spearman"}
PERFORMANCE_NAMES = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "f1": "F1",
                     "majority_baseline": "Majority baseline"}


class DiagnosticsTab(ResultPage):
    def build(self, content: tk.Frame) -> None:
        content.columnconfigure(0, weight=3, uniform="cols")
        content.columnconfigure(1, weight=2, uniform="cols")
        content.rowconfigure(1, weight=1)

        top = style.page(content)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=32, pady=(28, 16))
        style.heading(top, self.step.title).pack(anchor="w")
        style.hint(top, "Computed from the loaded model and test data, so available before any run.").pack(
            anchor="w", pady=(4, 0))

        # ---- left: correlated pairs ----
        left = style.page(content)
        left.grid(row=1, column=0, sticky="nsew", padx=(32, 12), pady=(0, 24))
        style.field_label(left, "Strongly correlated features").pack(anchor="w")
        controls = style.page(left)
        controls.pack(fill="x", pady=(8, 8))
        style.text(controls, "Threshold |r| ≥").pack(side="left")
        self.threshold = tk.StringVar(value="0.8")
        ttk.Spinbox(controls, from_=0.5, to=0.99, increment=0.05, textvariable=self.threshold, width=6).pack(
            side="left", padx=(6, 16))
        style.text(controls, "Coefficient").pack(side="left")
        self.coefficient = tk.StringVar(value="Pearson")
        ttk.Combobox(controls, textvariable=self.coefficient, values=list(COEFFICIENTS), state="readonly",
                     width=10).pack(side="left", padx=(6, 16))
        ttk.Button(controls, text="Update", bootstyle="outline", command=self.draw_pairs).pack(side="left")

        self.pairs_note = style.text(left, "", wrap=640)
        self.pairs_note.pack(anchor="w", pady=(0, 8))
        self.pairs = style.DataTable(left, height=14)
        self.pairs.pack(fill="both", expand=True)

        # ---- right: model performance ----
        right = style.page(content)
        right.grid(row=1, column=1, sticky="nsew", padx=(12, 32), pady=(0, 24))
        style.field_label(right, "Model performance (test data)").pack(anchor="w", pady=(0, 8))
        self.performance = style.DataTable(right, height=4)
        self.performance.pack(fill="x")
        self.performance_note = style.text(right, "", wrap=420)
        self.performance_note.pack(anchor="w", pady=(12, 0))

    def refresh(self) -> None:
        self.draw_pairs()
        perf = self.analysis.performance
        table = performance_table(perf)
        table["measure"] = table["measure"].map(lambda m: PERFORMANCE_NAMES.get(m, m))
        self.performance.show(table, {"measure": "Measure", "value": "Value"}, decimals=3,
                              widths={"measure": 200, "value": 100})
        margin = perf["accuracy"] - perf["majority_baseline"]
        if margin < 0.05:
            style.set_text(self.performance_note,
                           f"Accuracy is only {margin:+.3f} above always predicting the most common class. "
                           "The model learned little, so its explanations — agreeing or not — say little "
                           "about the data.", "danger")
        else:
            style.set_text(self.performance_note,
                           f"Accuracy is {margin:+.3f} above always predicting the most common class, so the "
                           "explanations describe a model that learned from its features.", "success")

    def draw_pairs(self) -> None:
        try:
            threshold = float(self.threshold.get())
            pairs = correlated_pairs(self.analysis.X, threshold, COEFFICIENTS[self.coefficient.get()])
        except ValueError:
            style.set_text(self.pairs_note, "The threshold must be a number between 0 and 1.", "danger")
            return
        self.pairs.show(correlated_pairs_table(pairs), {"feature_a": "Feature A", "feature_b": "Feature B",
                                                        "correlation": "Correlation"}, decimals=3,
                        widths={"feature_a": 220, "feature_b": 220, "correlation": 110})
        if pairs:
            style.set_text(self.pairs_note,
                           f"{len(pairs)} pairs with |r| ≥ {threshold:g}. Permuting one feature of such a pair "
                           "creates combinations that rarely occur in the data, so expect permutation "
                           "importance to disagree with SHAP and LIME on these features.", "warning")
        else:
            style.set_text(self.pairs_note, f"No pairs with |r| ≥ {threshold:g}.", "success")