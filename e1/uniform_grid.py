"""Run from any directory with Python 3, NumPy and Matplotlib."""
import csv
from decimal import Decimal, localcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIMS = [2, 3, 8, 16, 32, 64, 128]
SEEDS = range(596, 601)
N = 10_000
Q = 128


def measure(seed, dim):
    rng = np.random.default_rng([seed, dim])
    base = rng.random((N, dim))
    queries = rng.random((Q, dim))
    # Store only occupied cell addresses. Packing bits also works above 64 dimensions.
    cells = np.packbits(base >= 0.5, axis=1)
    occupied = len(np.unique(cells, axis=0))
    total = 2 ** dim
    with localcontext() as ctx:
        ctx.prec = 50
        empty_fraction = Decimal(total - occupied) / Decimal(total)
    base_sq = np.einsum("ij,ij->i", base, base)
    ratios = []
    for group in np.array_split(queries, 8):
        sq = base_sq + np.sum(group * group, axis=1)[:, None] - 2 * (group @ base.T)
        ratios.extend(np.sqrt(np.maximum(0, sq.min(axis=1)) / sq.max(axis=1)))
    return dict(seed=seed, dimension=dim, points=N, queries=Q, bins_per_axis=2,
                occupied_cells=occupied, total_cells=total, empty_fraction=empty_fraction,
                points_per_occupied_cell=N / occupied, mean_nearest_farthest_ratio=np.mean(ratios))


def main():
    rows = [measure(seed, dim) for dim in DIMS for seed in SEEDS]
    with (ROOT / "bench/results/e1-uniform.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6))
    panels = [
        ("empty_fraction", "Empty grid cells", "Percent of all cells", 100),
        ("points_per_occupied_cell", "Points per occupied cell", "Mean count (log scale)", 1),
        ("mean_nearest_farthest_ratio", "Nearest / farthest distance", "Mean ratio across queries", 1),
    ]
    for ax, (field, title, ylabel, scale) in zip(axes, panels):
        series = np.array([[float(r[field]) * scale for r in rows if r["dimension"] == d] for d in DIMS])
        ax.plot(DIMS, series.mean(axis=1), color="#185d77", marker="o", linewidth=2)
        ax.fill_between(DIMS, series.min(axis=1), series.max(axis=1), color="#185d77", alpha=0.18)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMS, labels=list(map(str, DIMS)))
        ax.set(title=title, xlabel="Dimensions", ylabel=ylabel)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(-4, 105)
    axes[1].set_yscale("log")
    axes[2].set_ylim(0, 1)
    fig.suptitle("Higher dimensions leave uniform grid cells empty and narrow distance contrast",
                 x=0.065, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.065, 0.04, "10,000 uniform points • 128 independent queries per run • 2 bins per axis"
             " • Lines show five-seed means; shading spans seed minima and maxima.", fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.91))
    fig.savefig(ROOT / "docs/figures/e1-uniform.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
