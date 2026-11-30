#!/usr/bin/env python3
"""Draw the README's one-picture summary: an MD cell list (left) next to
vector search with data-adaptive IVF cells (right).

    python3 viz/overview_figure.py        # writes docs/figures/overview.svg

A 2D sketch with fixed seeds, not measured data. Needs only numpy.
"""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures" / "overview.svg"

W, H = 1000, 520
PANEL = 300                 # side of each square panel
LX, RX, Y0 = 70, 630, 100   # panel origins
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"

INK, MUTED, GRID, LINE = "#1f2328", "#59636e", "#d1d9e0", "#afb8c1"
BLUE, BLUE_FILL, RED = "#0969da", "#ddf4ff", "#cf222e"

svg = []


def add(s):
    svg.append(s)


def text(x, y, s, size=14, color=INK, weight="normal", anchor="start"):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')


def circle(x, y, r, fill, stroke="none", sw=0, extra=""):
    add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}" {extra}/>')


def star(x, y, r, fill):
    pts = []
    for i in range(10):
        a = -np.pi / 2 + i * np.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append(f"{x + rr * np.cos(a):.1f},{y + rr * np.sin(a):.1f}")
    add(f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="white" stroke-width="1.2"/>')


def clip_halfplane(poly, a, b):
    """Keep the part of a convex polygon where a . p <= b (Sutherland-Hodgman)."""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        p_in, q_in = a @ p <= b, a @ q <= b
        if p_in:
            out.append(p)
        if p_in != q_in:
            t = (b - a @ p) / (a @ (q - p))
            out.append(p + t * (q - p))
    return out


def voronoi_cells(centroids, size):
    """Voronoi cell of each centroid, clipped to the square [0, size]^2."""
    box = [np.array(v, float) for v in [(0, 0), (size, 0), (size, size), (0, size)]]
    cells = []
    for i, ci in enumerate(centroids):
        poly = box
        for j, cj in enumerate(centroids):
            if i != j:  # closer to ci than cj:  2 p.(cj-ci) <= |cj|^2 - |ci|^2
                poly = clip_halfplane(poly, cj - ci, (cj @ cj - ci @ ci) / 2)
        cells.append(poly)
    return cells


# ---------------------------------------------------------------- frame
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    f'font-family="{FONT}">')
# Own light background so the figure reads the same in GitHub's dark theme.
add(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="#ffffff" stroke="{GRID}"/>')
add(f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
    f'markerHeight="8" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>')

# ---------------------------------------------------------------- left: MD cell list
rng = np.random.default_rng(596)
m = 5
cell = PANEL / m
text(LX, 50, "Molecular dynamics", 20, weight="600")
text(LX, 74, "3D space · uniform cell list (lmd.c)", 14, MUTED)

target = np.array([2.5 * cell + 7, 2.5 * cell - 9])
ci, cj = int(target[0] // cell), int(target[1] // cell)
for di in (-1, 0, 1):
    for dj in (-1, 0, 1):
        add(f'<rect x="{LX + (ci + di) * cell:.1f}" y="{Y0 + (cj + dj) * cell:.1f}" '
            f'width="{cell:.1f}" height="{cell:.1f}" fill="{BLUE_FILL}"/>')
for k in range(m + 1):
    add(f'<line x1="{LX + k * cell:.1f}" y1="{Y0}" x2="{LX + k * cell:.1f}" y2="{Y0 + PANEL}" '
        f'stroke="{LINE}" stroke-width="1"/>')
    add(f'<line x1="{LX}" y1="{Y0 + k * cell:.1f}" x2="{LX + PANEL}" y2="{Y0 + k * cell:.1f}" '
        f'stroke="{LINE}" stroke-width="1"/>')

rc = cell  # cutoff = cell size
circle(LX + target[0], Y0 + target[1], rc, "none", BLUE, 1.5, 'stroke-dasharray="5 4"')
# Atoms: a jittered lattice, the way a liquid looks -- every cell holds a few.
lattice = np.array([(x, y) for x in np.arange(18, PANEL, 33) for y in np.arange(18, PANEL, 33)], float)
atoms = lattice + rng.uniform(-11, 11, lattice.shape)
atoms = atoms[np.linalg.norm(atoms - target, axis=1) > 14]
for a in atoms:
    near = np.linalg.norm(a - target) <= rc
    circle(LX + a[0], Y0 + a[1], 6, BLUE if near else "#8c959f", "white", 1)
circle(LX + target[0], Y0 + target[1], 7, RED, "white", 1.5)

text(LX + PANEL / 2, Y0 + PANEL + 32, "Scan the 3 × 3 × 3 = 27 cells around each atom.", 14,
     anchor="middle")
text(LX + PANEL / 2, Y0 + PANEL + 54, "Every cell holds a few atoms, so this is cheap.", 14,
     MUTED, anchor="middle")

# ---------------------------------------------------------------- right: vector search, IVF
text(RX, 50, "Vector search", 20, weight="600")
text(RX, 74, "d = 128 · data-adaptive cells (IVF, k-means)", 14, MUTED)

centers = np.array([(55, 60), (165, 45), (250, 110), (75, 175), (175, 160),
                    (245, 240), (110, 255)], float)
sizes = [26, 20, 24, 22, 30, 20, 24]
pts = np.vstack([c + rng.normal(0, 21, (n, 2)) for c, n in zip(centers, sizes)])
pts = np.clip(pts, 8, PANEL - 8)

cent = centers + rng.normal(0, 4, centers.shape)  # a few Lloyd steps from near the truth
for _ in range(10):
    assign = np.argmin(((pts[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
    cent = np.array([pts[assign == i].mean(0) for i in range(len(cent))])

query = np.array([150.0, 118.0])
order = np.argsort(((cent - query) ** 2).sum(1))
probed = set(order[:2].tolist())  # nprobe = 2
neighbours = np.argsort(((pts - query) ** 2).sum(1))[:5]

for i, poly in enumerate(voronoi_cells(cent, PANEL)):
    path = " ".join(f"{LX * 0 + RX + p[0]:.1f},{Y0 + p[1]:.1f}" for p in poly)
    add(f'<polygon points="{path}" fill="{BLUE_FILL if i in probed else "#ffffff"}" '
        f'stroke="{LINE}" stroke-width="1.2"/>')
add(f'<rect x="{RX}" y="{Y0}" width="{PANEL}" height="{PANEL}" fill="none" stroke="{LINE}" '
    f'stroke-width="1.2"/>')
for n in neighbours:
    add(f'<line x1="{RX + query[0]:.1f}" y1="{Y0 + query[1]:.1f}" x2="{RX + pts[n][0]:.1f}" '
        f'y2="{Y0 + pts[n][1]:.1f}" stroke="{BLUE}" stroke-width="1.2" opacity="0.7"/>')
nset = set(neighbours.tolist())
for i, p in enumerate(pts):
    if i in nset:
        circle(RX + p[0], Y0 + p[1], 5, BLUE, "white", 1)
    else:
        circle(RX + p[0], Y0 + p[1], 3.4, "#8c959f")
for c in cent:  # centroids as small crosses
    x, y = RX + c[0], Y0 + c[1]
    add(f'<path d="M{x - 5:.1f},{y:.1f} H{x + 5:.1f} M{x:.1f},{y - 5:.1f} V{y + 5:.1f}" '
        f'stroke="{INK}" stroke-width="2"/>')
star(RX + query[0], Y0 + query[1], 11, RED)

text(RX + PANEL / 2, Y0 + PANEL + 32, "Search only the cells nearest the query.", 14,
     anchor="middle")
text(RX + PANEL / 2, Y0 + PANEL + 54, "Cells follow the data, so few are empty.", 14,
     MUTED, anchor="middle")

# ---------------------------------------------------------------- middle: the bridge
mx = (LX + PANEL + RX) / 2
ay = Y0 + PANEL / 2 - 18
add(f'<line x1="{LX + PANEL + 30}" y1="{ay}" x2="{RX - 30}" y2="{ay}" stroke="{MUTED}" '
    f'stroke-width="2" marker-end="url(#arrow)"/>')
text(mx, ay - 30, "same question:", 14, MUTED, anchor="middle")
text(mx, ay - 12, "the k nearest neighbours", 15, INK, "600", anchor="middle")
sup = 'dy="-7" font-size="11"'
text(mx, ay + 34, "but a uniform grid in 128 dims", 13, MUTED, anchor="middle")
# Spaces after a superscript are given as dx: renderers drop a tspan's leading space.
text(mx, ay + 53, f'has 3<tspan {sup}>128</tspan><tspan dy="7" dx="4">≈ 10</tspan>'
     f'<tspan {sup}>61</tspan><tspan dy="7" dx="4">neighbour</tspan>', 13, MUTED, anchor="middle")
text(mx, ay + 72, "cells, almost all of them empty", 13, MUTED, anchor="middle")

# ---------------------------------------------------------------- legend
ly = H - 34
add(f'<line x1="40" y1="{ly - 26}" x2="{W - 40}" y2="{ly - 26}" stroke="{GRID}"/>')
lx = W / 2 - 250
circle(lx, ly - 5, 6, RED)
text(lx + 12, ly, "atom / query", 13, MUTED)
lx += 125
add(f'<rect x="{lx - 7}" y="{ly - 12}" width="14" height="14" fill="{BLUE_FILL}" stroke="{LINE}"/>')
text(lx + 12, ly, "cells searched", 13, MUTED)
lx += 130
circle(lx, ly - 5, 6, BLUE)
text(lx + 12, ly, "neighbours found", 13, MUTED)
lx += 145
add(f'<path d="M{lx - 5},{ly - 5} H{lx + 5} M{lx},{ly - 10} V{ly}" stroke="{INK}" stroke-width="2"/>')
text(lx + 12, ly, "cell centroid", 13, MUTED)

add("</svg>")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(svg) + "\n")
print(f"wrote {OUT}")
