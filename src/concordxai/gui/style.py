"""Colours, fonts and small building blocks shared by every tab, so the whole window looks the same.

Plain tk widgets are used where exact colours matter (header, step bar, cards);
ttk widgets (entries, buttons, spinboxes...) keep the ttkbootstrap theme.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont

import pandas as pd
import ttkbootstrap as ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

THEME = "bootstrap-light"

# Colours
HEADER = "#1F2A37"       # dark bar at the top
WHITE = "#FFFFFF"
PAGE = "#FFFFFF"         # background of the pages
BORDER = "#DEE2E6"       # card borders and table lines
TEXT = "#1F2937"
MUTED = "#6B7280"        # hints and secondary text
NOT_READY = "#9AA1AB"    # step names that have no data yet (still clickable)
PRIMARY = "#0A58CA"      # active step; same blue as the theme's primary buttons
SUCCESS = "#1E8449"
DANGER = "#C0392B"
WARNING = "#B9770E"
STATUS_BG = "#F3F4F6"

STATE_COLOURS = {"success": SUCCESS, "danger": DANGER, "warning": WARNING, "muted": MUTED, "normal": TEXT}


def _family() -> str:
    available = set(tkfont.families())
    for name in ("Segoe UI", "Inter", "Helvetica Neue", "Helvetica", "DejaVu Sans"):
        if name in available:
            return name
    return "TkDefaultFont"


class Fonts:
    """Filled in by setup() (fonts can only be looked up once a window exists)."""
    family = "TkDefaultFont"
    body = heading = title = label = small = card_title = big = nav = mono = (family, 10)


# Call once after creating the window: picks the font and styles the ttk widgets.
def setup(root: tk.Misc) -> None:
    f = _family()
    Fonts.family = f
    Fonts.body = (f, 10)
    Fonts.small = (f, 9)
    Fonts.label = (f, 10, "bold")
    Fonts.card_title = (f, 11, "bold")
    Fonts.heading = (f, 17, "bold")
    Fonts.title = (f, 14, "bold")
    Fonts.big = (f, 22, "bold")
    Fonts.nav = (f, 11)
    Fonts.mono = ("Consolas", 10)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
        tkfont.nametofont(name).configure(family=f, size=10)
    root.configure(background=PAGE)


# ---- building blocks ----

def heading(parent, text: str) -> tk.Label:
    return tk.Label(parent, text=text, font=Fonts.heading, fg=TEXT, bg=_bg(parent), anchor="w")


def field_label(parent, text: str) -> tk.Label:
    return tk.Label(parent, text=text, font=Fonts.label, fg=TEXT, bg=_bg(parent), anchor="w")


def hint(parent, text: str, wrap: int = 0) -> tk.Label:
    return tk.Label(parent, text=text, font=Fonts.small, fg=MUTED, bg=_bg(parent), anchor="w", justify="left",
                    wraplength=wrap)


def text(parent, value: str = "", state: str = "normal", font=None, wrap: int = 0) -> tk.Label:
    return tk.Label(parent, text=value, font=font or Fonts.body, fg=STATE_COLOURS[state], bg=_bg(parent),
                    anchor="w", justify="left", wraplength=wrap)


# Makes a label wrap its text to the width it is given, so long sentences never run off the window
# (the space available changes with the window size and with Windows display scaling).
def auto_wrap(label: tk.Label, margin: int = 8) -> tk.Label:
    label.bind("<Configure>", lambda e: label.configure(wraplength=max(200, e.width - margin)), add="+")
    return label


def set_text(label: tk.Label, value: str, state: str = "normal") -> None:
    label.configure(text=value, fg=STATE_COLOURS[state])


# A white box with a thin border; put the content in the returned inner frame.
def card(parent, padding: int = 20) -> tuple[tk.Frame, tk.Frame]:
    outer = tk.Frame(parent, bg=WHITE, highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER)
    inner = tk.Frame(outer, bg=WHITE)
    inner.pack(fill="both", expand=True, padx=padding, pady=padding)
    return outer, inner


# Rows of "name ... value" separated by thin lines, like the tables in the mockup.
def info_table(parent, rows: dict[str, str]) -> tk.Frame:
    frame = tk.Frame(parent, bg=_bg(parent))
    frame.columnconfigure(1, weight=1)
    for i, (name, value) in enumerate(rows.items()):
        tk.Frame(frame, bg=BORDER, height=1).grid(row=2 * i, column=0, columnspan=2, sticky="ew")
        tk.Label(frame, text=name, font=Fonts.body, fg=TEXT, bg=_bg(parent)).grid(
            row=2 * i + 1, column=0, sticky="w", padx=(10, 0), pady=6)
        tk.Label(frame, text=value, font=Fonts.body, fg=TEXT, bg=_bg(parent)).grid(
            row=2 * i + 1, column=1, sticky="e", padx=(0, 10), pady=6)
    tk.Frame(frame, bg=BORDER, height=1).grid(row=2 * len(rows), column=0, columnspan=2, sticky="ew")
    return frame


# Shows one Matplotlib Figure from core/plots.py; show() replaces it with another.
# The frame does not grow to the figure's size: the figure is resized to fit the space it gets.
class FigureView(tk.Frame):
    def __init__(self, parent) -> None:
        super().__init__(parent, bg=WHITE, highlightthickness=1, highlightbackground=BORDER)
        self.pack_propagate(False)
        self.canvas: FigureCanvasTkAgg | None = None

    def show(self, fig: Figure) -> None:
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

    @property
    def figure(self) -> Figure | None:
        return self.canvas.figure if self.canvas is not None else None


# A table (ttk.Treeview) filled from a DataFrame. Clicking a header sorts by that column
# (click again to reverse). Numbers are rounded for display only; the DataFrame keeps full precision.
class DataTable(tk.Frame):
    def __init__(self, parent, height: int = 12) -> None:
        super().__init__(parent, bg=_bg(parent))
        self.tree = ttk.Treeview(self, show="headings", height=height)
        down = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        across = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=down.set, xscrollcommand=across.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        down.grid(row=0, column=1, sticky="ns")
        across.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.data = pd.DataFrame()
        self.sorted_by: tuple[str, bool] | None = None

    # columns: {DataFrame column: header text}; only these columns are shown, in this order.
    # widths: optional {DataFrame column: pixels}; by default text 170, numbers 80.
    def show(self, data: pd.DataFrame, columns: dict[str, str], decimals: int = 4,
             widths: dict[str, int] | None = None) -> None:
        self.data, self.columns, self.decimals = data.reset_index(drop=True), columns, decimals
        self.sorted_by = None
        self.tree.configure(columns=list(columns))
        for i, (name, header) in enumerate(columns.items()):
            numeric = pd.api.types.is_numeric_dtype(data[name])
            width = (widths or {}).get(name, 80 if numeric else 170)
            width = max(width, self._fit(header, data[name]))  # never cut off a header or a value
            # Numbers align right; the first column (the names) on the left; other text is centred.
            anchor = "e" if numeric else ("w" if i == 0 else "center")
            self.tree.heading(name, text=header, command=lambda n=name: self.sort(n))
            self.tree.column(name, anchor=anchor, width=width, minwidth=40, stretch=i == 0)
        self._fill(self.data)

    # Pixels needed to show the header and the longest value in full, at the screen's scaling.
    def _fit(self, header: str, values: pd.Series) -> int:
        # The theme may draw headers in either font, so measure with the wider one.
        fonts = [tkfont.nametofont("TkHeadingFont"), tkfont.nametofont("TkDefaultFont")]
        texts = [header] + [self._format(v) for v in values]
        return max(f.measure(s) for f in fonts for s in texts) + 32  # room for padding and the sort click

    def sort(self, column: str) -> None:
        ascending = not (self.sorted_by == (column, True))
        self.sorted_by = (column, ascending)
        self._fill(self.data.sort_values(column, ascending=ascending, kind="stable"))

    def rows(self) -> list[tuple]:
        return [tuple(self.tree.item(i, "values")) for i in self.tree.get_children()]

    def _fill(self, data: pd.DataFrame) -> None:
        self.tree.delete(*self.tree.get_children())
        for _, row in data.iterrows():
            self.tree.insert("", "end", values=[self._format(row[c]) for c in self.columns])

    def _format(self, value) -> str:
        if isinstance(value, float):
            return f"{value:.{self.decimals}f}"
        return str(value)


def page(parent) -> tk.Frame:
    return tk.Frame(parent, bg=PAGE)


def _bg(widget) -> str:
    try:
        return widget.cget("bg")
    except tk.TclError:  # ttk widgets have no bg option
        return PAGE


# ---- the step bar: "1 Load  2 Settings  3 Results ..." with the active step underlined ----
# Every step can be clicked; steps without data yet are drawn in grey.

class StepBar(tk.Frame):
    def __init__(self, parent, names: list[str], on_select) -> None:
        super().__init__(parent, bg=WHITE)
        self.on_select = on_select
        self.ready = [True] * len(names)
        self.active = 0
        self.items: list[tuple[tk.Label, tk.Frame]] = []
        row = tk.Frame(self, bg=WHITE)
        row.pack(side="top", fill="x", padx=16)
        for i, name in enumerate(names):
            cell = tk.Frame(row, bg=WHITE)
            cell.pack(side="left")
            label = tk.Label(cell, text=name, font=Fonts.nav, bg=WHITE, padx=14, pady=12)
            label.pack()
            line = tk.Frame(cell, height=3, bg=WHITE)
            line.pack(fill="x")
            label.bind("<Button-1>", lambda _e, i=i: self.on_select(i))
            self.items.append((label, line))
        tk.Frame(self, bg=BORDER, height=1).pack(side="bottom", fill="x")
        self._paint()

    def set_active(self, index: int) -> None:
        self.active = index
        self._paint()

    def set_ready(self, index: int, ready: bool) -> None:
        self.ready[index] = ready
        self._paint()

    def _paint(self) -> None:
        for i, (label, line) in enumerate(self.items):
            active = i == self.active
            colour = PRIMARY if active else (TEXT if self.ready[i] else NOT_READY)
            label.configure(fg=colour, font=(Fonts.family, 11, "bold") if active else Fonts.nav,
                            cursor="" if active else "hand2")
            line.configure(bg=PRIMARY if active else WHITE)