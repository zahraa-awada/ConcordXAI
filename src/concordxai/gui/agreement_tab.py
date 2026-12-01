"""Step 4: how far the methods agree on the overall (global) ranking of the features.

Left: the rank of each feature for every method (plot_rank_dots); a long grey line = disagreement.
Right: a heatmap of one agreement metric for every pair of methods, and a table of all of them.

Agreement is computed on each method's mean importance over the seeds, the same values as the
Results step. How much that agreement could change from seed to seed is the Noise step's job.
At the global level only the four unsigned metrics are used (importances have no sign).
"""

from __future__ import annotations

import tkinter as tk

import numpy as np
import ttkbootstrap as ttk

from concordxai.core.explanation import Explanation
from concordxai.core.plots import plot_agreement_heatmap, plot_rank_dots
from concordxai.gui import style
from concordxai.gui.steps import ResultPage
from concordxai.io.export import agreement_table, metrics_for
from concordxai.session import METHOD_NAMES

# Names shown to the user for each agreement metric (also used by the Noise and Local steps).
METRIC_NAMES = {
    "feature_agreement": "Feature agreement",
    "rank_agreement": "Rank agreement",
    "sign_agreement": "Sign agreement",
    "signed_rank_agreement": "Signed rank agreement",
    "rank_correlation": "Rank correlation",
    "pairwise_rank_agreement": "Pairwise rank agreement",
}
TOP_K_METRICS = {"feature_agreement", "rank_agreement", "sign_agreement", "signed_rank_agreement"}


# One global explanation per method: its mean importance over the seeds.
def mean_explanations(runs: dict[str, list[Explanation]]) -> list[Explanation]:
    return [
        Explanation(method=m, values=np.mean([r.global_importance() for r in rs], axis=0),
                    feature_names=rs[0].feature_names, signed=False)
        for m, rs in runs.items()
    ]


class AgreementTab(ResultPage):
    def build(self, content: tk.Frame) -> None:
        content.columnconfigure(0, weight=1, uniform="cols")
        content.columnconfigure(1, weight=1, uniform="cols")
        content.rowconfigure(1, weight=1)

        top = style.page(content)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=32, pady=(28, 16))
        style.heading(top, self.step.title).pack(anchor="w")
        self.subtitle = style.hint(top, "")
        self.subtitle.pack(anchor="w", pady=(4, 0))

        # ---- left: ranks per method ----
        left = style.page(content)
        left.grid(row=1, column=0, sticky="nsew", padx=(32, 12), pady=(0, 24))
        style.field_label(left, "Rank of each feature by method").pack(anchor="w")
        style.hint(left, "Top features by average rank. A long grey line means the methods rank it "
                         "differently.").pack(anchor="w", pady=(2, 8))
        self.ranks = style.FigureView(left)
        self.ranks.pack(fill="both", expand=True)

        # ---- right: one metric as a heatmap, then all metrics as a table ----
        right = style.page(content)
        right.grid(row=1, column=1, sticky="nsew", padx=(12, 32), pady=(0, 24))
        controls = style.page(right)
        controls.pack(fill="x", pady=(0, 8))
        style.field_label(controls, "Metric").pack(side="left")
        self.metric = tk.StringVar()
        self.metric_box = ttk.Combobox(controls, textvariable=self.metric, state="readonly", width=28)
        self.metric_box.pack(side="left", padx=(8, 0))
        self.metric_box.bind("<<ComboboxSelected>>", lambda _e: self.draw_heatmap())

        self.heatmap = style.FigureView(right)
        self.heatmap.pack(fill="both", expand=True)

        style.field_label(right, "All metrics for each pair of methods").pack(anchor="w", pady=(14, 6))
        self.table = style.DataTable(right, height=4)
        self.table.pack(fill="x")

    def refresh(self) -> None:
        runs = self.analysis.runs
        k = self.analysis.settings.k
        self.subtitle.configure(
            text=f"Computed on each method's mean importance over the seeds · top-k metrics use k = {k}.")

        self.agreement = agreement_table(mean_explanations(runs), k=k, level="global")
        self.metric_keys = metrics_for("global")
        labels = [self.label(m, k) for m in self.metric_keys]
        self.metric_box.configure(values=labels)
        self.metric.set(self.label("rank_correlation", k))

        # One row per metric, one column per pair of methods (fits the width better than the other way round).
        pairs = [f"{METHOD_NAMES[a]} – {METHOD_NAMES[b]}"
                 for a, b in zip(self.agreement["method_a"], self.agreement["method_b"])]
        table = self.agreement[self.metric_keys].T
        table.columns = pairs
        table.insert(0, "metric", labels)
        self.table.show(table, {"metric": "Metric", **{p: p for p in pairs}}, decimals=2,
                        widths={"metric": 190, **{p: 130 for p in pairs}})

        self.ranks.show(plot_rank_dots(runs))
        self.draw_heatmap()

    @staticmethod
    def label(metric: str, k: int) -> str:
        return f"{METRIC_NAMES[metric]} (k = {k})" if metric in TOP_K_METRICS else METRIC_NAMES[metric]

    # The metric key of the label chosen in the box.
    @property
    def metric_key(self) -> str:
        k = self.analysis.settings.k
        return {self.label(m, k): m for m in self.metric_keys}[self.metric.get()]

    def draw_heatmap(self) -> None:
        self.heatmap.show(plot_agreement_heatmap(self.agreement, self.metric_key))