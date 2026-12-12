"""Step 5: is the disagreement between two methods real, or just seed noise?

For every pair of methods: agreement with each other (cross) vs with itself across seeds (self),
a p-value and an effect size (see core/stability.py).

Top: plot_noise_baseline, one panel per pair. Bottom: the numbers and a verdict in words.
Level "Global" compares the overall rankings (all pairs); "Local" compares row by row (SHAP vs LIME).
"""

from __future__ import annotations

import tkinter as tk
from functools import partial
from itertools import combinations

import pandas as pd
import ttkbootstrap as ttk

from concordxai.core.plots import plot_noise_baseline
from concordxai.core.stability import NoiseComparison, min_effect_for, noise_baseline
from concordxai.gui import style
from concordxai.gui.agreement_tab import METRIC_NAMES
from concordxai.gui.steps import ResultPage
from concordxai.io.export import ALL_FEATURE_METRICS, TOP_K_METRICS, metrics_for
from concordxai.session import METHOD_NAMES

GLOBAL, LOCAL = "Global (overall ranking)", "Local (row by row, SHAP vs LIME)"
LEVELS = {GLOBAL: "global", LOCAL: "local"}


class NoiseTab(ResultPage):
    def build(self, content: tk.Frame) -> None:
        content.columnconfigure(0, weight=1)
        content.rowconfigure(2, weight=1, minsize=300)  # the plot keeps a readable height on small screens

        top = style.page(content)
        top.grid(row=0, column=0, sticky="ew", padx=32, pady=(28, 12))
        style.heading(top, self.step.title).pack(anchor="w")
        style.auto_wrap(style.hint(top, "Each method compared with itself across seeds (its noise) and with the "
                                        "other method. Below the dashed line = a difference large enough to matter.")).pack(anchor="w", fill="x", pady=(4, 0))

        controls = style.page(content)
        controls.grid(row=1, column=0, sticky="ew", padx=32, pady=(0, 8))
        style.field_label(controls, "Level").pack(side="left")
        self.level = tk.StringVar(value=GLOBAL)
        self.level_box = ttk.Combobox(controls, textvariable=self.level, state="readonly", width=32)
        self.level_box.pack(side="left", padx=(8, 20))
        self.level_box.bind("<<ComboboxSelected>>", lambda _e: self._level_changed())
        style.field_label(controls, "Metric").pack(side="left")
        self.metric = tk.StringVar()
        self.metric_box = ttk.Combobox(controls, textvariable=self.metric, state="readonly", width=28)
        self.metric_box.pack(side="left", padx=(8, 0))
        self.metric_box.bind("<<ComboboxSelected>>", lambda _e: self.draw())

        self.figure = style.FigureView(content)
        self.figure.grid(row=2, column=0, sticky="nsew", padx=32, pady=(0, 12))

        bottom = style.page(content)
        bottom.grid(row=3, column=0, sticky="ew", padx=32, pady=(0, 20))
        self.table = style.DataTable(bottom, height=3)
        self.table.pack(fill="x")
        self.verdicts = style.page(bottom)
        self.verdicts.pack(fill="x", pady=(10, 0))

    def refresh(self) -> None:
        runs = self.analysis.runs
        levels = [GLOBAL]
        if {"shap", "lime"} <= set(runs):
            levels.append(LOCAL)  # local agreement needs two local methods
        self.level_box.configure(values=levels)
        self.level.set(GLOBAL)
        self._level_changed()

    @property
    def level_key(self) -> str:
        return LEVELS[self.level.get()]

    def _label(self, metric: str) -> str:
        k = self.analysis.settings.k
        return f"{METRIC_NAMES[metric]} (k = {k})" if metric in TOP_K_METRICS else METRIC_NAMES[metric]

    def _level_changed(self) -> None:
        self.metric_keys = metrics_for(self.level_key)  # local adds the two sign metrics
        labels = [self._label(m) for m in self.metric_keys]
        self.metric_box.configure(values=labels)
        if self.metric.get() not in labels:
            self.metric.set(self._label("rank_correlation"))
        self.draw()

    @property
    def metric_key(self) -> str:
        return {self._label(m): m for m in self.metric_keys}[self.metric.get()]

    def _metric_function(self, name: str):
        if name in TOP_K_METRICS:
            return partial(TOP_K_METRICS[name], k=self.analysis.settings.k)
        return ALL_FEATURE_METRICS[name]

    # The methods compared at this level: all of them globally, only SHAP and LIME locally.
    def _runs(self) -> dict:
        runs = self.analysis.runs
        if self.level_key == "local":
            return {m: r for m, r in runs.items() if m in ("shap", "lime")}
        return dict(runs)

    def draw(self) -> None:
        runs, metric = self._runs(), self._metric_function(self.metric_key)
        name = self._label(self.metric_key)
        min_effect = min_effect_for(self.metric_key, self.analysis.settings.k)
        self.figure.show(plot_noise_baseline(runs, metric, name, level=self.level_key, min_effect=min_effect))
        self.results = [noise_baseline(runs[a], runs[b], metric, self.level_key, min_effect=min_effect)
                        for a, b in combinations(runs, 2)]
        self._fill_table()
        self._fill_verdicts(name)

    def _fill_table(self) -> None:
        rows = [{
            "pair": f"{METHOD_NAMES[r.method_a]} – {METHOD_NAMES[r.method_b]}",
            "self_a": r.self_a.mean, "self_b": r.self_b.mean, "cross": r.cross.mean,
            "effect": r.effect, "p": r.p_value, "verdict": r.verdict,
        } for r in self.results]
        # Self A / Self B / Cross are means over the pairs of runs; Effect = mean self - cross.
        columns = {"pair": "Pair", "self_a": "Self A", "self_b": "Self B", "cross": "Cross",
                   "effect": "Effect", "p": "p-value", "verdict": "Verdict"}
        self.table.show(pd.DataFrame(rows), columns, decimals=3,
                        widths={"pair": 170, "verdict": 150, **{c: 75 for c in ("self_a", "self_b", "cross",
                                                                                "effect", "p")}})

    # One plain sentence per pair, coloured by the verdict.
    def _fill_verdicts(self, metric_name: str) -> None:
        for child in self.verdicts.winfo_children():
            child.destroy()
        for r in self.results:
            style.auto_wrap(style.text(self.verdicts, verdict_sentence(r, metric_name),
                                       state=VERDICT_STATES[r.verdict])).pack(
                anchor="w", fill="x", pady=2)


VERDICT_STATES = {"Beyond noise": "danger", "Beyond noise, small": "warning", "Within noise": "success",
                  "Too few seeds": "muted"}


# One sentence per pair.
def verdict_sentence(r: NoiseComparison, metric_name: str) -> str:
    a, b = METHOD_NAMES[r.method_a], METHOD_NAMES[r.method_b]
    numbers = (f"Their {metric_name.lower()} is {r.cross.mean:.2f}, against {r.self_mean:.2f} for "
               f"{METHOD_NAMES[r.noisier]} with itself (effect {r.effect:+.2f}, p = {r.p_value:.3f}).")
    if r.verdict == "Too few seeds":
        return f"{a} – {b}: too few seeds to test. Use at least 3 seeds per method (5 recommended)."
    if r.verdict == "Beyond noise":
        return f"{a} – {b}: disagreement beyond seed noise. {numbers}"
    if r.verdict == "Beyond noise, small":
        return f"{a} – {b}: beyond seed noise, but small. {numbers}"
    return f"{a} – {b}: within seed noise. {numbers}"