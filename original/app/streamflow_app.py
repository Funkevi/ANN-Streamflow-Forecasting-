"""Streamflow Forecasting desktop app: replay the test years and compare both networks.

Double-click for the window. From a terminal:
  streamflow.exe --selftest                 check the models against the notebook's scores
  streamflow.exe --forecast 2008-04-30      print one day's forecasts
Add --out FILE to either one to save the text as well.
"""
from __future__ import annotations

import argparse
import ctypes
import random
import sys
import tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import ttk

import numpy as np

from forecaster import WINDOW, Forecaster

SURFACE, PAGE = "#ffffff", "#f5f6f7"
INK, MUTED, GRID = "#191919", "#5f6368", "#e4e6e8"
COLORS = {"Actual": INK, "LSTM": "#257de0", "ANN": "#f47230"}
RAIN = "#00a888"
FONT = "Segoe UI"
RIVER = "Fish River near Fort Kent, Maine (USGS gauge 01013500)"


def nice_ticks(top: float) -> list[float]:
    """Round tick values from 0 up to at least `top`."""
    raw = max(top, 1e-6) / 4
    base = 10 ** np.floor(np.log10(raw))
    step = next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= raw)
    return [step * i for i in range(int(np.ceil(top / step)) + 1)]


class Chart(tk.Canvas):
    """A small line/bar chart with one y axis, a legend and a hover read-out."""

    def __init__(self, parent: tk.Widget, title: str, scale: float, on_click=None) -> None:
        super().__init__(parent, bg=SURFACE, highlightthickness=0)
        self.title, self.k, self.on_click = title, scale, on_click
        self.labels: list[str] = []
        self.lines: list[tuple[str, np.ndarray, str]] = []
        self.bars: np.ndarray | None = None
        self.dots: list[tuple[str, int, float, str]] = []
        self.marker: int | None = None
        self.unit = ""
        self.ticks: list[tuple[int, str]] = []
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda _e: self.delete("hover"))
        self.bind("<Button-1>", self._click)

    def _x(self, i: float) -> float:
        n = max(len(self.labels) - (0 if self.bars is not None or self.dots else 1), 1)
        half = 0.5 if self.bars is not None or self.dots else 0.0
        return self.left + (i + half) * (self.right - self.left) / n

    def _y(self, v: float) -> float:
        return self.bottom - v / self.top_value * (self.bottom - self.top)

    def draw(self) -> None:
        self.delete("all")
        if not self.labels:
            return
        k, w, h = self.k, self.winfo_width(), self.winfo_height()
        self.left, self.right, self.top, self.bottom = 62 * k, w - 18 * k, 42 * k, h - 26 * k
        if self.right - self.left < 50 or self.bottom - self.top < 20:
            return
        values = [v for _n, series, _c in self.lines for v in (series.max(),)]
        values += [v for _n, _i, v, _c in self.dots]
        if self.bars is not None:
            values.append(float(self.bars.max()))
        ticks = nice_ticks(max(values + [1.0]))
        self.top_value = ticks[-1]
        self.create_text(14 * k, 16 * k, text=self.title, anchor="w", fill=INK,
                         font=(FONT, 11, "bold"))
        for v in ticks:
            y = self._y(v)
            self.create_line(self.left, y, self.right, y, fill=GRID)
            self.create_text(self.left - 8 * k, y, text=f"{v:,.0f}", anchor="e", fill=MUTED,
                             font=(FONT, 9))
        for i, text in self.ticks:
            self.create_text(self._x(i), self.bottom + 13 * k, text=text, fill=MUTED, font=(FONT, 9))
        if self.bars is not None:
            width = min((self.right - self.left) / len(self.bars) - 2 * k, 24 * k)
            for i, v in enumerate(self.bars):
                if v > 0:
                    x = self._x(i)
                    self.create_rectangle(x - width / 2, self._y(v), x + width / 2, self.bottom,
                                          fill=RAIN, outline="")
        if self.marker is not None:
            x = self._x(self.marker)
            self.create_line(x, self.top, x, self.bottom, fill=MUTED, width=1.5 * k, dash=(6, 4))
        for _name, series, color in self.lines:
            points = [c for i, v in enumerate(series) for c in (self._x(i), self._y(float(v)))]
            self.create_line(*points, fill=color, width=2 * k, joinstyle="round", capstyle="round")
        for _name, i, v, color in self.dots:
            x, y, r = self._x(i), self._y(v), 5 * k
            self.create_oval(x - r, y - r, x + r, y + r, fill=color, outline=SURFACE, width=2 * k)
        self._legend()

    def _legend(self) -> None:
        names = [(n, c) for n, _s, c in self.lines] + [(n, c) for n, _i, _v, c in self.dots]
        if len(names) < 2:
            return
        x = self.right
        for name, color in reversed(names):
            text = self.create_text(x, 16 * self.k, text=name, anchor="e", fill=MUTED, font=(FONT, 9))
            x = self.bbox(text)[0] - 6 * self.k
            self.create_line(x - 14 * self.k, 16 * self.k, x, 16 * self.k, fill=color, width=3 * self.k)
            x -= 28 * self.k

    def _nearest(self, px: float) -> int:
        spots = np.array([self._x(i) for i in range(len(self.labels))])
        return int(np.abs(spots - px).argmin())

    def _hover(self, event: tk.Event) -> None:
        self.delete("hover")
        if not self.labels or not self.left <= event.x <= self.right:
            return
        i, k = self._nearest(event.x), self.k
        rows = [(n, float(s[i])) for n, s, _c in self.lines if i < len(s)]
        rows += [(n, v) for n, j, v, _c in self.dots if j == i]
        if self.bars is not None and i < len(self.bars):
            rows.append(("Rain", float(self.bars[i])))
        if not rows:
            return
        digits = 1 if self.bars is not None else 0
        text = "\n".join([self.labels[i]] + [f"{n}: {v:,.{digits}f} {self.unit}" for n, v in rows])
        x = self._x(i)
        self.create_line(x, self.top, x, self.bottom, fill=MUTED, tags="hover")
        flip = x > (self.left + self.right) / 2
        label = self.create_text(x + (-14 if flip else 14) * k, self.top + 6 * k, text=text,
                                 anchor="ne" if flip else "nw", fill=SURFACE, font=(FONT, 9), tags="hover")
        x0, y0, x1, y1 = self.bbox(label)
        box = self.create_rectangle(x0 - 7 * k, y0 - 5 * k, x1 + 7 * k, y1 + 5 * k, fill=INK,
                                    outline="", tags="hover")
        self.tag_lower(box, label)

    def _click(self, event: tk.Event) -> None:
        if self.on_click and self.labels and self.left <= event.x <= self.right:
            self.on_click(self._nearest(event.x))


class App:
    def __init__(self, root: tk.Tk, model: Forecaster) -> None:
        self.root, self.model = root, model
        self.k = root.winfo_fpixels("1i") / 96
        root.title("Streamflow Forecasting")
        root.configure(bg=PAGE)
        width = min(int(1180 * self.k), root.winfo_screenwidth() - 40)
        height = min(int(780 * self.k), root.winfo_screenheight() - 90)
        root.geometry(f"{width}x{height}+20+10")
        root.minsize(int(960 * self.k), int(650 * self.k))
        self.index = tk.IntVar(value=int(np.argmax(model.actual)))
        self._build()
        self._fill_overview()
        self.show(self.index.get())

    def _pad(self, v: float) -> int:
        return int(v * self.k)

    def _label(self, parent, text="", size=10, color=INK, bold=False, **grid):
        label = tk.Label(parent, text=text, bg=parent["bg"], fg=color, anchor="w", justify="left",
                         font=(FONT, size, "bold" if bold else "normal"))
        label.grid(sticky="w", **grid)
        return label

    def _build(self) -> None:
        p, root = self._pad, self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        head = tk.Frame(root, bg=PAGE)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=p(20), pady=(p(14), p(8)))
        self._label(head, "Can a neural network predict tomorrow's river flow?", 17, bold=True)
        self._label(head, f"{RIVER}. Two networks saw 2000 to 2007, then forecast "
                          f"{len(self.model.actual)} days they had never seen.", 10, MUTED)

        charts = tk.Frame(root, bg=PAGE)
        charts.grid(row=1, column=0, sticky="nsew", padx=(p(20), p(12)))
        charts.columnconfigure(0, weight=1)
        for row, weight in enumerate((5, 4, 3)):
            charts.rowconfigure(row, weight=weight, uniform="charts")
        self.overview = Chart(charts, "River flow in the test years, ft³/s (click a day)", self.k, self.show)
        self.recent = Chart(charts, "The 30 days before, then the forecast, ft³/s", self.k)
        self.rain = Chart(charts, "Rain on those 30 days, mm", self.k)
        for row, chart in enumerate((self.overview, self.recent, self.rain)):
            chart.grid(row=row, column=0, sticky="nsew", pady=(0, p(10)))

        side = tk.Frame(root, bg=PAGE)
        side.grid(row=1, column=1, sticky="ns", padx=(0, p(20)))
        picker = self._card(side, 0)
        self._label(picker, "Forecast for", 10, MUTED, row=0, column=0, columnspan=2)
        self.day_label = self._label(picker, "", 16, bold=True, row=1, column=0, columnspan=2)
        ttk.Scale(picker, from_=0, to=len(self.model.actual) - 1, variable=self.index,
                  command=lambda v: self.show(round(float(v)))).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=p(6))
        last = len(self.model.actual) - 1
        miss = int(np.argmax(np.abs(self.model.predicted["LSTM"] - self.model.actual)))
        buttons = (("Previous day", lambda: self.show(self.index.get() - 1)),
                   ("Next day", lambda: self.show(self.index.get() + 1)),
                   ("Biggest flood", lambda: self.show(int(np.argmax(self.model.actual)))),
                   ("LSTM's worst miss", lambda: self.show(miss)),
                   ("Random day", lambda: self.show(random.randint(0, last))))
        for i, (text, action) in enumerate(buttons):
            ttk.Button(picker, text=text, command=action).grid(
                row=3 + i // 2, column=i % 2, sticky="ew", padx=(0, p(4)), pady=p(2))

        result = self._card(side, 1)
        self.values: dict[str, tuple[tk.Label, tk.Label]] = {}
        for i, name in enumerate(("Actual", "LSTM", "ANN")):
            tk.Frame(result, bg=COLORS[name], width=p(4)).grid(row=i, column=0, sticky="ns",
                                                               padx=(0, p(10)), pady=p(3))
            self._label(result, "Measured" if name == "Actual" else name, 10, MUTED, row=i, column=1)
            value = self._label(result, "", 13, bold=True, row=i, column=2, padx=(p(10), 0))
            error = self._label(result, "", 9, MUTED, row=i, column=3, padx=(p(8), 0))
            self.values[name] = (value, error)

        table = self._card(side, 2)
        self._label(table, "Typical error over all test days", 11, bold=True, row=0, column=0, columnspan=4)
        self._label(table, "RMSE in ft³/s, lower is better", 9, MUTED, row=1, column=0, columnspan=4)
        for col, text in enumerate(("", "All", "Normal", "Peak")):
            tk.Label(table, text=text, bg=SURFACE, fg=MUTED, font=(FONT, 9)).grid(
                row=2, column=col, sticky="e", padx=(p(10), 0), pady=(p(6), 0))
        scores = self.model.scores()
        for row, (name, score) in enumerate(scores.items(), start=3):
            self._label(table, name, 10, row=row, column=0)
            for col, group in enumerate(("all", "normal", "peak"), start=1):
                best = score[group] == min(s[group] for s in scores.values())
                tk.Label(table, text=f"{score[group]:,.0f}", bg=SURFACE, fg=INK,
                         font=(FONT, 10, "bold" if best else "normal")).grid(row=row, column=col, sticky="e",
                                                                             padx=(p(10), 0))
        self._label(table, f"Peak: top 10% of days, {self.model.peak_level:,.0f} ft³/s and up.\n"
                           "Bold: best. Last row uses no model.", 9, MUTED,
                    row=9, column=0, columnspan=4, pady=(p(6), 0))
        self._label(root, "Data: CAMELS (USGS flow, Daymet rain). For study only, not for flood warnings.",
                    9, MUTED, row=2, column=0, columnspan=2, padx=p(20), pady=(0, p(10)))
        root.bind("<Left>", lambda _e: self.show(self.index.get() - 1))
        root.bind("<Right>", lambda _e: self.show(self.index.get() + 1))

    def _card(self, parent: tk.Frame, row: int) -> tk.Frame:
        card = tk.Frame(parent, bg=SURFACE, padx=self._pad(16), pady=self._pad(12))
        card.grid(row=row, column=0, sticky="ew", pady=(0, self._pad(10)))
        return card

    def _fill_overview(self) -> None:
        m, chart = self.model, self.overview
        days = [m.day(i) for i in range(len(m.actual))]
        chart.labels = [f"{d:%d %b %Y}" for d in days]
        chart.ticks = [(i, f"{d:%b %Y}") for i, d in enumerate(days) if d.day == 1 and d.month % 3 == 1]
        chart.lines = [(n, m.predicted[n], COLORS[n]) for n in ("ANN", "LSTM")]
        chart.lines.append(("Measured", m.actual, COLORS["Actual"]))
        chart.unit = "ft³/s"

    def show(self, index: int) -> None:
        m = self.model
        index = max(0, min(index, len(m.actual) - 1))
        self.index.set(index)
        target, when, actual = int(m.targets[index]), m.day(index), float(m.actual[index])
        self.day_label["text"] = f"{when:%d %B %Y}"
        for name, (value, error) in self.values.items():
            flow = actual if name == "Actual" else float(m.predicted[name][index])
            value["text"] = f"{flow:,.0f} ft³/s"
            if name != "Actual":
                gap = (flow - actual) / actual * 100
                error["text"] = "spot on" if abs(gap) < 0.5 else f"{abs(gap):.0f}% too {'high' if gap > 0 else 'low'}"
        self.overview.marker = index
        days = [m.start.fromordinal(m.start.toordinal() + d) for d in range(target - WINDOW, target + 1)]
        labels = [f"{d:%d %b %Y}" for d in days]
        ticks = [(i, f"{days[i]:%d %b}") for i in range(0, WINDOW + 1, 5)]
        self.recent.labels, self.recent.ticks, self.recent.unit = labels, ticks, "ft³/s"
        self.recent.lines = [("Given", m.flow[target - WINDOW:target], MUTED)]
        self.recent.dots = [(n, WINDOW, float(m.predicted[n][index]), COLORS[n]) for n in ("ANN", "LSTM")]
        self.recent.dots.append(("Measured", WINDOW, actual, COLORS["Actual"]))
        self.rain.labels, self.rain.ticks, self.rain.unit = labels, ticks, "mm"
        self.rain.bars = m.rain[target - WINDOW:target]
        for chart in (self.overview, self.recent, self.rain):
            chart.draw()


def emit(text: str, out: str | None) -> None:
    """Print to the terminal that started this windowed program, and to a file if asked."""
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    if sys.stdout is None and ctypes.windll.kernel32.AttachConsole(-1):
        sys.stdout = open("CONOUT$", "w", encoding="utf-8")
    if sys.stdout is not None:
        print("\n" + text, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(prog="streamflow")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--forecast", metavar="YYYY-MM-DD")
    parser.add_argument("--out", metavar="FILE")
    args = parser.parse_args()
    model = Forecaster()
    if args.selftest:
        ok, report = model.selftest()
        emit(report, args.out)
        return 0 if ok else 1
    if args.forecast:
        try:
            i = model.index_of(date.fromisoformat(args.forecast))
        except ValueError as problem:
            emit(f"Cannot forecast {args.forecast}: {problem}", args.out)
            return 2
        emit("\n".join([f"Forecast for {model.day(i)}, {RIVER}"]
                       + [f"  {n:<9}{model.predicted[n][i]:9,.0f} ft3/s" for n in ("LSTM", "ANN")]
                       + [f"  Measured {model.actual[i]:9,.0f} ft3/s"]), args.out)
        return 0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except OSError:
        pass
    root = tk.Tk()
    App(root, model)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
