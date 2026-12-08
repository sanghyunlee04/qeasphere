"""Method figure: equal-area bisection, the subdivision levels of both families,
and the sqrt(3) step.

Usage:  python examples/make_method_figure.py <output_dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qeasphere.geometry import equal_area_split_point, normalize, slerp, triangle_area  # noqa: E402
from qeasphere.polyhedra import platonic_solid  # noqa: E402
from qeasphere.refine import equal_area_centre, refine, sqrt3  # noqa: E402
from qeasphere.subdivision import _initial_split, bisect  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, FAINT = "#1f1f1e", "#6b6a64", "#c9c8c2"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "dejavuserif"})


# ---------------------------------------------------------------- helpers
def view_matrix(elev_deg=20.0, azim_deg=30.0):
    e, a = np.radians(elev_deg), np.radians(azim_deg)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    # camera looks along -y' ; we use (x', z') as screen and y' as depth (towards viewer)
    return rx @ rz


def edges_of(faces):
    e = set()
    for f in faces:
        f = list(f)
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            e.add((min(a, b), max(a, b)))
    return sorted(e)


def draw_arcs(ax, verts, edges, M, **kw):
    t = np.linspace(0, 1, 24)
    for i, j in edges:
        p = slerp(np.repeat(verts[i][None], len(t), 0), np.repeat(verts[j][None], len(t), 0), t)
        q = p @ M.T
        front = q[:, 1] < 0  # towards the viewer
        q = np.where(front[:, None], q, np.nan)
        ax.plot(q[:, 0], q[:, 2], solid_capstyle="round", **kw)


def sphere_panel(ax, verts, faces, title, seed_verts, seed_faces, M, dots=False):
    disk = plt.Circle((0, 0), 1, facecolor="#f4f3ef", edgecolor=MUTED, lw=0.6, zorder=0)
    ax.add_patch(disk)
    draw_arcs(ax, verts, edges_of(faces), M, color=INK, lw=0.45, zorder=2)
    draw_arcs(ax, seed_verts, edges_of(seed_faces), M, color=BLUE, lw=1.3, zorder=3)
    if dots:
        q = verts @ M.T
        f = q[:, 1] < 0
        ax.plot(q[f, 0], q[f, 2], "o", ms=1.6, color=ORANGE, zorder=4)
    for line in ax.lines:
        line.set_clip_path(disk)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7.5, pad=2)


def gnomonic(points, centre):
    c = normalize(centre)
    e1 = normalize(np.cross(c, [0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.cross(c, [1.0, 0, 0]))
    e2 = np.cross(c, e1)
    p = np.atleast_2d(points)
    p = p / (p @ c)[:, None]
    return np.column_stack([p @ e1, p @ e2])


# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(7.0, 4.0))
gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1], hspace=0.18, wspace=0.05)
top = gs[0, :].subgridspec(1, 3, wspace=0.15)
M = view_matrix(18, 25)

# (a) equal-area bisection of one spherical triangle (gnomonic projection: arcs are straight)
ax = fig.add_subplot(top[1])
A = normalize(np.array([0.05, 0.55, 1.0]))
B = normalize(np.array([-0.55, -0.25, 1.0]))
C = normalize(np.array([0.62, -0.32, 1.0]))
D = equal_area_split_point(A[None], B[None], C[None])[0]
cen = normalize(A + B + C)
pa, pb, pc, pd = gnomonic(np.array([A, B, C, D]), cen)
ax.fill(*np.array([pa, pb, pd]).T, color=BLUE, alpha=0.16, lw=0)
ax.fill(*np.array([pa, pd, pc]).T, color=ORANGE, alpha=0.16, lw=0)
ax.plot(*np.array([pa, pb, pc, pa]).T, color=INK, lw=1.0)
ax.plot(*np.array([pa, pd]).T, color=INK, lw=1.0, ls="--")
for p, lab, off in ((pa, r"$\mathbf{v}_A$", (0, 0.035)), (pb, r"$\mathbf{v}_B$", (-0.08, -0.01)),
                    (pc, r"$\mathbf{v}_C$", (-0.08, -0.02)), (pd, r"$\mathbf{v}_D$", (-0.08, -0.015))):
    ax.plot(*p, "o", ms=3, color=INK)
    ax.text(p[0] + off[0], p[1] + off[1], lab, ha="center", fontsize=8)
mid_bd = (pb + pd) / 2
ax.text(mid_bd[0] - 0.05, mid_bd[1], r"$z$", ha="center", color=MUTED)
mid_dc = (pd + pc) / 2
ax.text(mid_dc[0] - 0.08, mid_dc[1], r"$a - z$", ha="center", color=MUTED)
ax.text(*((pa + pb + pd) / 3 + [0, -0.01]), r"$S/2$", ha="center", fontsize=8, color=BLUE)
ax.text(*((pa + pd + pc) / 3 + [0, -0.01]), r"$S/2$", ha="center", fontsize=8, color=ORANGE)
ax.text(*((pa + pb) / 2 + [0.03, 0.04]), r"$c$", ha="center", color=MUTED)
ang = np.linspace(np.arctan2(*(pb - pa)[::-1]), np.arctan2(*(pd - pa)[::-1]), 20)
ax.plot(pa[0] + 0.09 * np.cos(ang), pa[1] + 0.09 * np.sin(ang), color=MUTED, lw=0.7)
ax.text(pa[0] - 0.035, pa[1] - 0.14, r"$x$", color=MUTED)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("(a) Equal-area bisection", fontsize=7.5, loc="left")

# (b) levels of the icosahedral family
for row, (seed, final_b, tag) in enumerate((("icosahedron", 2, "b"),), start=1):
    sv, sf = platonic_solid(seed)
    stages = [(sv, np.array(sf), "Level 0"), (*_initial_split(seed), "Level 1")]
    vv, ff = _initial_split(seed)
    for k in (1, 2):
        vv, ff, _ = bisect(vv, ff)
        stages.append((vv, ff, f"{k} bisection" + ("s" if k > 1 else "")))
    rv, rf = refine(seed, "B" * final_b)
    stages.append((rv, rf, f"{final_b} bisections, reshaped"))
    for col, (pv, pf, title) in enumerate(stages):
        ax = fig.add_subplot(gs[row, col])
        if col == 0:
            title = f"({tag}) {seed.capitalize()}, level 0"
        sphere_panel(ax, pv, pf, title, sv, sf, M, dots=(col == 4))

fig.savefig(OUT / "Figure_method.pdf", bbox_inches="tight")
fig.savefig(OUT / "Figure_method.png", dpi=300, bbox_inches="tight")
print("method figure written; triangle areas (a):",
      triangle_area(A[None], B[None], D[None])[0], triangle_area(A[None], D[None], C[None])[0])
