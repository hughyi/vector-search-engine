"""Figures for the README, drawn only from the CSV files in bench/results.

    python3 viz/plots.py            # every figure whose CSV exists
    python3 viz/plots.py e1_cells   # one figure

Each figure is saved as PNG and PDF in docs/figures. Needs Matplotlib.
Colors: one blue ramp (light to dark) for the number of points.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
FIGURES = ROOT / "docs" / "figures"

BLUE_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]  # ordinal, light -> dark
BLUE3 = ["#84b9f3", "#257de0", "#0f4a96"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "lines.markersize": 3.5, "legend.frameon": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def read(name):
    path = RESULTS / name
    if not path.exists():
        return None
    with path.open() as f:
        return list(csv.DictReader(f))


def mean_by(rows, keys, field):
    """Mean of field over rows grouped by the tuple of keys (e.g. over seeds)."""
    acc = defaultdict(list)
    for r in rows:
        acc[tuple(r[k] for k in keys)].append(float(r[field]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def dim_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] * 0.9, ticks[-1] * 1.1)
    ax.set_xlabel("dimensions d")


def power_of_ten(n):
    """1000000 -> $10^{6}$ in mathtext."""
    return f"$10^{{{len(str(n)) - 1}}}$"


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.png")


def e1_cells():
    """Where the MD cell list fails: searching the own cell misses the true
    neighbours, and adding the neighbour cells needs more cells than points."""
    rows = read("e1_cells.csv")
    if rows is None:
        return
    m, d_max = 4, 32  # 4 bins per axis (with 2, the neighbour cells are the whole grid)
    rows = [r for r in rows if int(r["bins_per_axis"]) == m and int(r["dimension"]) <= d_max]
    if not rows:
        return
    ns = sorted({int(r["n"]) for r in rows})
    colors = dict(zip(ns, BLUE3 if len(ns) <= 3 else BLUE_RAMP))
    recall = mean_by(rows, ("n", "dimension"), "own_cell_recall")
    cells = mean_by(rows, ("n", "dimension"), "stencil_cells_log10")
    ticks = [2, 4, 8, 16, 32]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for n in ns:
        ds = sorted(int(k[1]) for k in recall if k[0] == str(n))
        a.plot(ds, [recall[(str(n), str(d))] for d in ds], color=colors[n], marker="o",
               label=f"{power_of_ten(n)} points")
    a.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    a.text(ticks[-1], 0.53, "half", color=MUTED, fontsize=9, ha="right")
    a.set(title="Search the own cell: misses the neighbours",
          ylabel="true 10 nearest found", ylim=(-0.03, 1.03))
    a.legend(fontsize=9)

    # The stencil's cell count does not depend on n (same queries for every n).
    ds = sorted(int(k[1]) for k in cells if k[0] == str(ns[0]))
    ys = [10 ** cells[(str(ns[0]), str(d))] for d in ds]
    b.plot(ds, ys, color=INK, marker="o")
    b.annotate("cells to check", (ds[-1], ys[-1]), textcoords="offset points", xytext=(-6, 0),
               ha="right", va="center", color=INK, fontsize=9)
    for n in ns:
        b.axhline(n, color=colors[n], linewidth=1.5)
        b.text(ticks[0], n * 1.8, f"{power_of_ten(n)} points", color=INK, fontsize=9)
        cross = next((d for d, y in zip(ds, ys) if y > n), None)
        if cross:  # first d where there are more cells to check than points to compare
            y = ys[ds.index(cross)]
            b.plot([cross], [y], "o", color=colors[n], markersize=8, zorder=3)
            b.annotate(f"d = {cross}", (cross, y), textcoords="offset points", xytext=(9, -11),
                       color=INK, fontsize=9)
    b.set_yscale("log")
    b.set(title="Add the neighbour cells: more cells than points", ylabel="count")
    for ax in (a, b):
        dim_axis(ax, ticks)
    fig.tight_layout()
    save(fig, "e1_cells")


FIGURES_BY_NAME = {"e1_cells": e1_cells}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES_BY_NAME:
        FIGURES_BY_NAME[name]()
