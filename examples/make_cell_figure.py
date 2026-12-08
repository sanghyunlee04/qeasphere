"""Cell comparison figure: area distortion (globe) and cell shape (regional zoom)
for QEAS Voronoi cells and other global grids of similar resolution.

Requires: h3, s2sphere, rhealpixdggs.
Usage:  python examples/make_cell_figure.py <output_dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from scipy.spatial import SphericalVoronoi  # noqa: E402

from qeasphere.geometry import normalize, triangle_area  # noqa: E402
from qeasphere.refine import refine  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED = "#1f1f1e", "#6b6a64"
plt.rcParams.update({"font.family": "serif", "font.size": 8})
# diverging: smaller than mean (blue) - neutral - larger than mean (orange)
CMAP = LinearSegmentedColormap.from_list("div", ["#1c5fae", "#2a78d6", "#9cc0ec", "#ecebe6",
                                                 "#f3b596", "#eb6834", "#b8461a"])
NORM = Normalize(-0.3, 0.3)  # log10(A / mean A): factor 2 either way

VIEW_LON, VIEW_LAT = 127.0, 30.0  # globe centre
ZOOM_LON, ZOOM_LAT, ZOOM_DEG = 127.5, 36.5, 9.0  # regional window (Korean Peninsula)


def lonlat_to_xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def area(poly):
    c = normalize(poly.mean(axis=0))
    nxt = np.roll(poly, -1, axis=0)
    return float(np.sum(triangle_area(np.repeat(c[None], len(poly), 0), poly, nxt)))


def frame(lon0, lat0):
    c = lonlat_to_xyz(np.array([lon0]), np.array([lat0]))[0]
    east = normalize(np.cross([0.0, 0.0, 1.0], c))
    north = np.cross(c, east)
    return c, east, north


# ---------------------------------------------------------------- grids
def grids():
    v, _ = refine("icosahedron", "B" * 8)
    sv = SphericalVoronoi(v)
    sv.sort_vertices_of_regions()
    yield "QEAS Voronoi\n$\\mathcal{B}^{8}$, 7,682 cells", [sv.vertices[r] for r in sv.regions]

    import h3
    cells = [c for r0 in h3.get_res0_cells() for c in h3.cell_to_children(r0, 2)]
    polys = []
    for c in cells:
        b = np.array(h3.cell_to_boundary(c))
        polys.append(lonlat_to_xyz(b[:, 1], b[:, 0]))
    yield f"H3\nres. 2, {len(polys):,} cells", polys

    import s2sphere
    polys = []
    cid, end = s2sphere.CellId.begin(5), s2sphere.CellId.end(5)
    while cid != end:
        cell = s2sphere.Cell(cid)
        p = np.array([[cell.get_vertex(i)[j] for j in range(3)] for i in range(4)])
        polys.append(normalize(p))
        cid = cid.next()
    yield f"S2\nlevel 5, {len(polys):,} cells", polys

    from rhealpixdggs.dggs import RHEALPixDGGS
    from rhealpixdggs.ellipsoids import Ellipsoid
    dg = RHEALPixDGGS(ellipsoid=Ellipsoid(R=1), N_side=3, max_areal_resolution=1e-12)
    polys = []
    for cell in dg.grid(3):
        b = np.array(cell.boundary(n=8, plane=False))
        polys.append(lonlat_to_xyz(b[:, 0], b[:, 1]))
    yield f"rHEALPix\nres. 3, {len(polys):,} cells", polys

    step = 3.0
    polys = []
    for lat in np.arange(-90, 90, step):
        for lon in np.arange(-180, 180, step):
            lo = np.linspace(lon, lon + step, 6)
            ring_lon = np.concatenate([lo, lo[::-1]])
            ring_lat = np.concatenate([np.full(6, lat), np.full(6, lat + step)])
            p = lonlat_to_xyz(ring_lon, ring_lat)
            keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12])
            polys.append(p[keep])
    yield f"Lat-lon\n$3^\\circ$, {len(polys):,} cells", polys


# ---------------------------------------------------------------- drawing
def globe(ax, polys, logratio):
    c, e, n = frame(VIEW_LON, VIEW_LAT)
    verts, cols = [], []
    for p, lr in zip(polys, logratio):
        if normalize(p.mean(axis=0)) @ c < 0.02:
            continue
        q = p[(p @ c) > -0.05]
        if len(q) < 3:
            continue
        verts.append(np.column_stack([q @ e, q @ n]))
        cols.append(lr)
    pc = PolyCollection(verts, array=np.array(cols), cmap=CMAP, norm=NORM, edgecolor="none")
    ax.add_collection(pc)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, edgecolor=MUTED, lw=0.6))
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")
    return pc


def zoom(ax, polys, logratio):
    c, e, n = frame(ZOOM_LON, ZOOM_LAT)
    r = np.tan(np.radians(ZOOM_DEG))
    verts, cols = [], []
    for p, lr in zip(polys, logratio):
        if normalize(p.mean(axis=0)) @ c < np.cos(np.radians(ZOOM_DEG * 1.8)):
            continue
        q = p / (p @ c)[:, None]  # gnomonic: cell edges that are great-circle arcs stay straight
        verts.append(np.column_stack([q @ e, q @ n]))
        cols.append(lr)
    ax.add_collection(PolyCollection(verts, array=np.array(cols), cmap=CMAP, norm=NORM,
                                     edgecolor=INK, linewidth=0.5))
    # coastline-free reference: graticule every 5 degrees
    for lon in np.arange(110, 146, 5):
        g = lonlat_to_xyz(np.full(50, lon), np.linspace(20, 55, 50))
        g = g / (g @ c)[:, None]
        ax.plot(g @ e, g @ n, color=MUTED, lw=0.3, ls=":")
    for lat in np.arange(25, 51, 5):
        g = lonlat_to_xyz(np.linspace(105, 150, 50), np.full(50, lat))
        g = g / (g @ c)[:, None]
        ax.plot(g @ e, g @ n, color=MUTED, lw=0.3, ls=":")
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED)
        s.set_linewidth(0.6)


data = list(grids())
fig, axes = plt.subplots(2, len(data), figsize=(7.2, 3.6), gridspec_kw={"hspace": 0.08, "wspace": 0.06})
for k, (name, polys) in enumerate(data):
    a = np.array([area(p) for p in polys])
    lr = np.log10(a / a.mean())
    pc = globe(axes[0, k], polys, lr)
    axes[0, k].set_title(name, fontsize=7)
    zoom(axes[1, k], polys, lr)
    print(name.replace("\n", " "), "area max/min", round(a.max() / a.min(), 3))
cb = fig.colorbar(pc, ax=axes, orientation="horizontal", fraction=0.04, pad=0.04, aspect=50)
ticks = np.log10([0.5, 0.7, 1, 1.4, 2])
cb.set_ticks(ticks)
cb.set_ticklabels(["0.5", "0.7", "1", "1.4", "2"])
cb.set_label("Cell area / mean cell area", fontsize=8)
cb.outline.set_edgecolor(MUTED)
fig.savefig(OUT / "Figure_cells.pdf", bbox_inches="tight")
fig.savefig(OUT / "Figure_cells.png", dpi=300, bbox_inches="tight")
print("cell figure written")
