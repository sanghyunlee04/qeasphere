"""DGGS figure: (a) cells of one root triangle and their binary paths,
(b) triangle cells and hexagonal Voronoi cells around a pentagon,
(c) variable-resolution cell set coloured by level.

Usage:  python examples/make_dggs_figure.py <output_dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

from qeasphere import dggs  # noqa: E402
from qeasphere.adaptive import tanh_density  # noqa: E402
from qeasphere.geometry import normalize, slerp  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, FAINT = "#1f1f1e", "#6b6a64", "#c9c8c2"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "dejavuserif"})


def gnomonic(c):
    c = normalize(np.asarray(c, float)[None])[0]
    a = np.array([0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = normalize(np.cross(a, c)[None])[0]
    ey = np.cross(c, ex)

    def proj(p):
        p = np.atleast_2d(p)
        w = p @ c
        return np.stack([(p @ ex) / w, (p @ ey) / w], axis=-1)
    return proj


def tri_segments(T, proj):
    seg = []
    for t in T:
        for i in range(3):
            seg.append(proj(np.array([t[i], t[(i + 1) % 3]])))
    return seg


def lonlat(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))

# ---------------- (a) one root triangle, levels 1-6, paths at level 3
ax = axs[0]
r0 = dggs.make_id(0)
R = dggs.vertices(r0)
proj = gnomonic(R.sum(axis=0))
for lev, lw, col in ((6, 0.25, FAINT), (5, 0.3, FAINT), (4, 0.35, MUTED), (3, 0.8, INK)):
    ids = [i for i in dggs.ids_at_level(lev) if dggs.root(int(i)) == 0]
    T = dggs.vertices_many(np.array(ids, dtype=np.uint64))
    ax.add_collection(LineCollection(tri_segments(T, proj), colors=col, linewidths=lw))
ax.add_collection(LineCollection(tri_segments([R], proj), colors=INK, linewidths=1.2))
for cid in [int(i) for i in dggs.ids_at_level(3) if dggs.root(int(i)) == 0]:
    xy = proj(dggs.vertices(cid).mean(axis=0))[0]
    ax.text(xy[0], xy[1], "".join(map(str, dggs.digits(cid))), ha="center", va="center", fontsize=5.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
v0 = proj(R[0])[0]
ax.plot(*v0, "o", ms=3, color=INK)
ax.annotate(r"$\mathbf{v}_0$", v0, textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
ax.set_title("(a) Cells of one root, levels 3–6", fontsize=8)

# ---------------- (b) level 6 triangles and hexagons around a pentagon
ax = axs[1]
L = 6
V, F = dggs._tables()
pent = dggs._ROOT_TRI[0][1]  # an icosahedron vertex (degree 10 in the root mesh)
c = V[pent]
proj = gnomonic(c)
T = V[F[L]]
near = T[(T @ c).min(axis=1) > np.cos(np.radians(12))]
ax.add_collection(LineCollection(tri_segments(near, proj), colors=FAINT, linewidths=0.4))
vid = dggs._root_vertex_id(int(pent))
done = set()
todo = [vid]
for _ in range(3):  # three rings of vertices
    nxt = []
    for w in todo:
        if w in done:
            continue
        done.add(w)
        nxt += dggs.vertex_neighbors(w, L)
    todo = nxt
polys = []
for w in done:
    P = dggs.dual_cell(w, L)
    if (P @ c).min() > np.cos(np.radians(11)):
        polys.append(proj(P))
ax.add_collection(PolyCollection(polys, facecolors="none", edgecolors=INK, linewidths=0.8))
pp = proj(dggs.dual_cell(vid, L))
ax.add_collection(PolyCollection([pp], facecolors="#e8e6df", edgecolors=INK, linewidths=0.8, zorder=0))
P = np.array([dggs.vertex_point(w) for w in done])
xy = proj(P)
ax.plot(xy[:, 0], xy[:, 1], ".", ms=2.5, color=INK)
ax.set_title("(b) Triangles and hexagons, level 6", fontsize=8)

# ---------------- (c) variable resolution, coloured by level
ax = axs[2]
centre = (127.5, 36.5)
rho = tanh_density(centre_lonlat=centre, radius_deg=15.0, width_deg=5.0, ratio=4.0)
cells = sorted(dggs.adaptive_cells(rho, 8000))
T = dggs.cell_vertices_mixed(cells)
lev = np.array([dggs.level(x) for x in cells])
c = lonlat(*centre)
proj = gnomonic(c)
keep = (T @ c).min(axis=1) > np.cos(np.radians(40))
cmap = plt.get_cmap("Greys")
levs = np.unique(lev[keep])
cols = {k: cmap(0.22 + 0.6 * (k - levs.min()) / max(1, levs.max() - levs.min())) for k in levs}
ax.add_collection(PolyCollection([proj(t) for t in T[keep]], facecolors=[cols[k] for k in lev[keep]],
                                 edgecolors="white", linewidths=0.15))
for k in levs:
    ax.plot([], [], "s", color=cols[k], mec=MUTED, mew=0.3, label=f"level {k}")
ax.legend(loc="lower left", fontsize=6, frameon=False, handlelength=1, borderaxespad=0.2)
ax.set_title("(c) Variable resolution ($q = 4$)", fontsize=8)
lim = np.tan(np.radians(30))
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)

for ax in axs:
    ax.set_aspect("equal")
    ax.autoscale_view() if ax is not axs[2] else None
    ax.axis("off")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"Figure_dggs.{ext}", dpi=300)
print("saved", OUT / "Figure_dggs.pdf")
