"""Figures for the README, drawn only from the CSV files in bench/results.

    python3 viz/plots.py            # every figure whose CSV exists
    python3 viz/plots.py e1_cells   # one figure

Each figure is saved as PNG and PDF in docs/figures. Needs Matplotlib.
Colors: one blue ramp (light to dark) for ordered values such as the number
of points or the dimension, and orange for the real data set (SIFT1M).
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
ORANGE = "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
DIM_TICKS = [2, 4, 8, 16, 32, 64, 128]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "lines.markersize": 5, "legend.frameon": False, "axes.titlesize": 11,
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


def dim_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(DIM_TICKS, labels=[str(t) for t in DIM_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("Dimensions d")


def pow10(n):
    """Label for a power of ten, e.g. 1000000 -> n = 10^6 in mathtext."""
    return f"n = $10^{{{len(str(n)) - 1}}}$"


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.png")


def e1_cells():
    rows = read("e1_cells.csv")
    if rows is None:
        return
    ns = sorted({int(r["n"]) for r in rows})
    ms = sorted({int(r["bins_per_axis"]) for r in rows})
    dims = sorted({int(r["dimension"]) for r in rows})
    per_cell = mean_by(rows, ("n", "bins_per_axis", "dimension"), "points_per_occupied_cell")
    own = mean_by(rows, ("n", "bins_per_axis", "dimension"), "own_cell_recall")
    sten = mean_by(rows, ("n", "bins_per_axis", "dimension"), "stencil_recall")
    colors = dict(zip(ns, BLUE3 if len(ns) <= 3 else BLUE_RAMP))
    style = {2: "--", 4: "-", 16: ":"}

    def series(table, n, m):
        xs = [d for d in dims if (str(n), str(m), str(d)) in table]
        return xs, [table[(str(n), str(m), str(d))] for d in xs]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    (a, b), (c, e) = axes
    for n in ns:
        for m in ms:
            label = f"{pow10(n)}, {m} bins per axis"
            a.plot(*series(per_cell, n, m), style.get(m, "-"), color=colors[n], marker="o", label=label)
            b.plot(*series(own, n, m), style.get(m, "-"), color=colors[n], marker="o", label=label)
    a.set_yscale("log")
    a.set(title="Points per occupied cell", ylabel="Mean count (log scale)")
    b.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    b.text(40, 0.52, "half of the true neighbours", color=MUTED, fontsize=9)
    b.set(title="Search only the query's own cell", ylabel="Recall@10 (true neighbours found)",
          ylim=(-0.03, 1.03))
    b.legend(fontsize=8, loc="upper right")
    for ax in (a, b):
        dim_axis(ax)

    m_st = max(m for m in ms if m >= 4) if any(m >= 4 for m in ms) else None
    if m_st is not None:
        for n in ns:
            c.plot(*series(sten, n, m_st), color=colors[n], marker="o", label=pow10(n))
        c.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
        c.legend(fontsize=8, loc="lower left")
    c.set(title=f"Search the own cell and its neighbours ({m_st} bins per axis)",
          ylabel="Recall@10", ylim=(-0.03, 1.03))
    dim_axis(c)

    # Cost: every cell of the stencil must be looked up; brute force compares
    # n points. Measured mean cell count (the grid does not wrap around, so
    # edge cells have fewer neighbours than the 3^d of a periodic MD box).
    if m_st is not None:
        cells = mean_by(rows, ("n", "bins_per_axis", "dimension"), "stencil_cells_log10")
        xs = [d for d in dims if d <= 32 and (str(ns[0]), str(m_st), str(d)) in cells]
        ys = [10 ** cells[(str(ns[0]), str(m_st), str(d))] for d in xs]
        e.plot(xs, ys, color=INK, marker="o", label=f"cells in the stencil ({m_st} bins per axis, measured)")
        e.plot(xs, [3.0 ** d for d in xs], ":", color=MUTED, linewidth=1.5,
               label="$3^d$ (periodic box, as in MD)")
        for n in ns:
            cross = next((d for d, y in zip(xs, ys) if y > n), None)
            e.axhline(n, color=colors[n], linewidth=1.5)
            e.text(xs[0], n * 1.6, f"{pow10(n)} points", color=INK, fontsize=9)
            if cross:  # first d where the stencil has more cells than there are points
                y = ys[xs.index(cross)]
                e.plot([cross], [y], "o", color=colors[n], markersize=9, zorder=3)
                e.annotate(f"d = {cross}", (cross, y), textcoords="offset points",
                           xytext=(10, -12), color=INK, fontsize=9)
    e.set_yscale("log")
    e.set(title="Cost: neighbour cells to look up vs points to compare", ylabel="Count (log scale)")
    dim_axis(e)
    e.set_xticks([t for t in DIM_TICKS if t <= 32], labels=[str(t) for t in DIM_TICKS if t <= 32])
    e.set_xlim(1.8, 36)
    e.legend(fontsize=8, loc="upper left")

    seeds = len({r["seed"] for r in rows})
    fig.suptitle("E1: a uniform grid of cells stops finding neighbours as the dimension grows",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.01, f"Uniform random points in [0,1)^d, {rows[0]['queries']} queries, "
             f"means over {seeds} seeds. Source: bench/results/e1_cells.csv", color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, "e1_cells")


def e1_concentration():
    hist, pairs, cells = read("e1_pair_hist.csv"), read("e1_pairs.csv"), read("e1_cells.csv")
    if hist is None or pairs is None:
        return
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.2))
    show = [d for d in (2, 8, 32, 128) if any(r["dataset"] == "Uniform" and r["dimension"] == str(d) for r in hist)]
    for d, color in zip(show, BLUE_RAMP):
        rs = [r for r in hist if r["dataset"] == "Uniform" and r["dimension"] == str(d)]
        a.plot([(float(r["r_over_mean_lo"]) + float(r["r_over_mean_hi"])) / 2 for r in rs],
               [float(r["density"]) for r in rs], color=color, label=f"uniform, d = {d}")
    real = sorted({r["dataset"] for r in hist} - {"Uniform"})
    for name in real[:1]:
        rs = [r for r in hist if r["dataset"] == name]
        a.plot([(float(r["r_over_mean_lo"]) + float(r["r_over_mean_hi"])) / 2 for r in rs],
               [float(r["density"]) for r in rs], color=ORANGE, label=f"{name}, d = {rs[0]['dimension']}")
    a.set(title="Pair distances, in units of the mean", xlabel="distance / mean distance",
          ylabel="density", xlim=(0, 2.5))
    a.legend(fontsize=8)

    spread = mean_by([r for r in pairs if r["dataset"] == "Uniform"], ("dimension",), "std_over_mean")
    xs = sorted(int(k[0]) for k in spread)
    b.plot(xs, [spread[(str(d),)] for d in xs], color=BLUE3[1], marker="o", label="uniform")
    for name in real:
        sp = mean_by([r for r in pairs if r["dataset"] == name], ("dimension",), "std_over_mean")
        for (d,), v in sp.items():
            b.plot([int(d)], [v], "o", color=ORANGE, markersize=8)
            b.annotate(name, (int(d), v), textcoords="offset points", xytext=(-8, 8), ha="right", color=INK)
    b.set(title="Spread of pair distances (std / mean)", ylabel="std / mean")
    dim_axis(b)

    if cells is not None:
        ratio = mean_by(cells, ("n", "dimension"), "nearest_farthest_ratio")
        ns = sorted({int(k[0]) for k in ratio})
        for n, color in zip(ns, BLUE3):
            ds = sorted(int(k[1]) for k in ratio if k[0] == str(n))
            c.plot(ds, [ratio[(str(n), str(d))] for d in ds], color=color, marker="o",
                   label=pow10(n))
        c.legend(fontsize=8)
    c.set(title="Nearest / farthest distance from a query", ylabel="mean ratio", ylim=(0, 1))
    dim_axis(c)
    fig.suptitle("E1: in high dimensions all distances look alike", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, -0.03, "Sources: bench/results/e1_pair_hist.csv, e1_pairs.csv, e1_cells.csv",
             color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, "e1_concentration")


def e1_intrinsic_dim():
    pairs, local = read("e1_pairs.csv"), read("e1_local_dim.csv")
    if pairs is None or local is None:
        return
    k_mid = sorted({int(r["k"]) for r in local})[len({r["k"] for r in local}) // 2]
    local_k = [r for r in local if int(r["k"]) == k_mid]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, rows, field, title in (
            (axes[0], pairs, "corr_dim", "Correlation dimension (pair counts $C(r) \\sim r^D$)"),
            (axes[1], local_k, "local_dimension", f"Local dimension (Levina-Bickel, k = {k_mid})")):
        uni = mean_by([r for r in rows if r["dataset"] == "Uniform"], ("dimension",), field)
        xs = sorted(int(k[0]) for k in uni)
        ax.plot(xs, xs, ":", color=MUTED, linewidth=1, label="estimate = d")
        ax.plot(xs, [uni[(str(d),)] for d in xs], color=BLUE3[1], marker="o", label="uniform random")
        for name in sorted({r["dataset"] for r in rows} - {"Uniform"}):
            est = mean_by([r for r in rows if r["dataset"] == name], ("dimension",), field)
            for (d,), v in est.items():
                ax.plot([int(d)], [v], "o", color=ORANGE, markersize=8)
                ax.annotate(f"{name}: {v:.1f}", (int(d), v), textcoords="offset points",
                            xytext=(-8, -4), ha="right", va="top", color=INK)
        ax.set_yscale("log", base=2)
        ax.set_yticks(DIM_TICKS, labels=[str(t) for t in DIM_TICKS])
        ax.set(title=title, ylabel="estimated dimension")
        dim_axis(ax)
        ax.legend(fontsize=8, loc="upper left")
    n = pairs[0]["n"]
    fig.suptitle("E1: how many dimensions the data actually uses", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, -0.03, f"Samples of {int(n):,} points; means over seeds. Uniform estimates fall below d "
             "for large d because the sample is too small to show all dimensions. "
             "Sources: bench/results/e1_pairs.csv, e1_local_dim.csv", color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, "e1_intrinsic_dim")


FIGURES_BY_NAME = {"e1_cells": e1_cells, "e1_concentration": e1_concentration,
                   "e1_intrinsic_dim": e1_intrinsic_dim}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES_BY_NAME:
        FIGURES_BY_NAME[name]()
