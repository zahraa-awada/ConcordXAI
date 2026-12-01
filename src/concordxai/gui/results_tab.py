"""Step 3: what each method says, before comparing them.

Left: one row per feature with each method's global importance and rank (results_table).
Right: one plot of the chosen method. The views offered depend on the method:
    every method       -> bar chart of its top features (plot_importance)
    SHAP only          -> the SHAP summary / beeswarm (plot_shap_beeswarm)
    SHAP and LIME      -> the explanation of one explained row (plot_local_row)
"""

from __future__ import annotations

import tkinter as tk

import ttkbootstrap as ttk

from concordxai.core.plots import plot_importance, plot_local_row, plot_shap_beeswarm
from concordxai.gui import style
from concordxai.gui.steps import ResultPage
from concordxai.io.export import results_table
from concordxai.session import METHOD_NAMES

BARS, BEESWARM, ONE_ROW = "Bar chart", "SHAP summary (beeswarm)", "One explained row"
TOP = 10  # features shown in the plots


class ResultsTab(ResultPage):
    def build(self, content: tk.Frame) -> None:
        content.columnconfigure(0, weight=1, uniform="cols")
        content.columnconfigure(1, weight=1, uniform="cols")
        content.rowconfigure(1, weight=1)

        top = style.page(content)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=32, pady=(28, 16))
        style.heading(top, self.step.title).pack(anchor="w")
        style.hint(top, "Each method's own result, in its own unit. The next steps compare them.").pack(
            anchor="w", pady=(4, 0))

        # ---- left: the table ----
        left = style.page(content)
        left.grid(row=1, column=0, sticky="nsew", padx=(32, 12), pady=(0, 24))
        style.field_label(left, "Global importance and rank (1 = most important)").pack(anchor="w")
        style.hint(left, "Mean over the seeds; # = rank. Click a column header to sort.").pack(anchor="w", pady=(2, 8))
        self.table = style.DataTable(left, height=18)
        self.table.pack(fill="both", expand=True)

        # ---- right: the controls and the plot ----
        right = style.page(content)
        right.grid(row=1, column=1, sticky="nsew", padx=(12, 32), pady=(0, 24))
        controls = style.page(right)
        controls.pack(fill="x", pady=(0, 8))

        style.field_label(controls, "Method").pack(side="left")
        self.method = tk.StringVar()
        self.method_box = ttk.Combobox(controls, textvariable=self.method, state="readonly", width=14)
        self.method_box.pack(side="left", padx=(8, 20))
        self.method_box.bind("<<ComboboxSelected>>", lambda _e: self._method_changed())

        style.field_label(controls, "View").pack(side="left")
        self.view = tk.StringVar()
        self.view_box = ttk.Combobox(controls, textvariable=self.view, state="readonly", width=24)
        self.view_box.pack(side="left", padx=(8, 20))
        self.view_box.bind("<<ComboboxSelected>>", lambda _e: self._view_changed())

        # Only shown for the "One explained row" view.
        self.row_controls = style.page(controls)
        style.field_label(self.row_controls, "Row").pack(side="left")
        self.row = tk.StringVar()
        self.row_box = ttk.Combobox(self.row_controls, textvariable=self.row, state="readonly", width=8)
        self.row_box.pack(side="left", padx=(8, 0))
        self.row_box.bind("<<ComboboxSelected>>", lambda _e: self.draw())

        self.figure = style.FigureView(right)
        self.figure.pack(fill="both", expand=True)

    # A new run arrived: refill the table and the method list, then draw.
    def refresh(self) -> None:
        runs = self.analysis.runs
        table = results_table(runs)
        columns, widths = {"feature": "Feature"}, {}
        for m in runs:
            columns[m] = METHOD_NAMES[m]
            columns[f"{m}_rank"] = "#"   # the rank next to each method's value
            widths[m], widths[f"{m}_rank"] = 80, 40
        self.table.show(table, columns, widths=widths)

        self.method_box.configure(values=[METHOD_NAMES[m] for m in runs])
        self.method.set(METHOD_NAMES[next(iter(runs))])
        n_rows = len(self.analysis.data.get("X_explain", []))
        self.row_box.configure(values=[str(i) for i in range(n_rows)])
        self.row.set("0")
        self._method_changed()

    # The method key ("shap", "lime", "permutation") of the name chosen in the box.
    @property
    def method_key(self) -> str:
        return {name: key for key, name in METHOD_NAMES.items()}[self.method.get()]

    def views(self) -> list[str]:
        if self.method_key == "shap":
            return [BARS, BEESWARM, ONE_ROW]
        if self.method_key == "lime":
            return [BARS, ONE_ROW]
        return [BARS]  # permutation importance is global: no per-row view

    def _method_changed(self) -> None:
        views = self.views()
        self.view_box.configure(values=views)
        if self.view.get() not in views:
            self.view.set(BARS)
        self._view_changed()

    def _view_changed(self) -> None:
        if self.view.get() == ONE_ROW:
            self.row_controls.pack(side="left")
        else:
            self.row_controls.pack_forget()
        self.draw()

    def draw(self) -> None:
        runs = self.analysis.runs[self.method_key]
        X_explain = self.analysis.data.get("X_explain")
        view = self.view.get()
        if view == BEESWARM:
            fig = plot_shap_beeswarm(runs, X_explain, top=TOP)
        elif view == ONE_ROW:
            fig = plot_local_row(runs, int(self.row.get()), X_explain, top=TOP)
        else:
            fig = plot_importance(runs, top=TOP)
        self.figure.show(fig)