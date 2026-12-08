"""Evaluation of the QEAS DGGS against common global grids (Section: DGGS comparison).

Usage:  python examples/dggs_evaluation.py
Writes results/dggs_evaluation.csv.

Grids (about 2-6 x 10^4 cells each; the metrics hardly depend on the level):
  triangles   QEAS (aperture 2), icosahedral midpoint subdivision (class I geodesic
              triangles, aperture 4), HTM (octahedron, midpoint, aperture 4),
              ISEA4T (icosahedral Snyder equal-area projection, aperture 4)
  hexagons    QEAS even level (Voronoi of vertices), class II with midpoint
              bisection (same topology, no equal-area split), class I geodesic
              (Voronoi of the icosahedral midpoint grid), ISEA4H (Snyder projection,
              aperture 4), H3 (aperture 7)
  quads       S2, rHEALPix, latitude-longitude (reference)

Metrics (Kimerling et al. 1999; Gregory et al. 2008), cells as spherical polygons:
  area_cv, area_range      cell area variation (max/min)
  ipq_mean, ipq_cv         compactness, isoperimetric quotient 4 pi A / P^2
  spacing_cv, spacing_range  distance between centres of edge-adjacent cells
  wall_offset              mean distance between the midpoint of the shared wall and
                           the midpoint of the centre-to-centre arc, over the
                           centre distance (cell-wall midpoint criterion)
"""

import csv
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, SphericalVoronoi

from qeasphere import dggs, isea
from qeasphere.geometry import arc_length, normalize, triangle_area

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def lonlat_to_xyz(lon_deg, lat_deg):
    lon, lat = np.radians(lon_deg), np.radians(lat_deg)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def metrics(name, family, aperture, polys, centres, note=""):
    t0 = time.perf_counter()
    centres = normalize(np.asarray(centres, float))
    area, perim = np.empty(len(polys)), np.empty(len(polys))
    for i, p in enumerate(polys):
        c = normalize(p.mean(axis=0)[None])[0]
        q = np.roll(p, -1, axis=0)
        area[i] = triangle_area(np.repeat(c[None], len(p), 0), p, q).sum()
        perim[i] = arc_length(p, q).sum()
    ipq = 4 * np.pi * area / perim ** 2
    # edge adjacency from shared boundary segments (rounded end points)
    seg = {}
    for i, p in enumerate(polys):
        k = np.round(p * 1e8).astype(np.int64)
        q = np.roll(p, -1, axis=0)
        kq = np.roll(k, -1, axis=0)
        for a, b, ka, kb in zip(p, q, map(tuple, k), map(tuple, kq)):
            if ka == kb:
                continue
            key = (ka, kb) if ka < kb else (kb, ka)
            seg.setdefault(key, []).append((i, a, b))
    walls = {}
    for lst in seg.values():
        if len(lst) != 2:
            continue
        (i, a, b), (j, _, _) = lst
        L = float(arc_length(a[None], b[None])[0])
        w = walls.setdefault((min(i, j), max(i, j)), [0.0, np.zeros(3)])
        w[0] += L
        w[1] += L * normalize(((a + b) / 2)[None])[0]
    pairs = np.array(list(walls.keys()))
    wl = np.array([w[0] for w in walls.values()])
    wm = normalize(np.array([w[1] for w in walls.values()]))
    keep = wl > 0.05 * np.median(wl)  # ignore point contacts and degenerate walls
    pairs, wm = pairs[keep], wm[keep]
    c1, c2 = centres[pairs[:, 0]], centres[pairs[:, 1]]
    d = arc_length(c1, c2)
    off = arc_length(wm, normalize((c1 + c2) / 2)) / d
    row = dict(grid=name, family=family, aperture=aperture, cells=len(polys),
               area_sum=area.sum() / (4 * np.pi),
               area_cv=area.std() / area.mean(), area_range=area.max() / area.min(),
               ipq_mean=ipq.mean(), ipq_cv=ipq.std() / ipq.mean(),
               spacing_cv=d.std() / d.mean(), spacing_range=d.max() / d.min(),
               wall_offset=off.mean(), note=note)
    print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()},
          f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    return row


def midpoint_mesh(V, F, k):
    """k levels of 1-to-4 midpoint subdivision, vertices on the sphere."""
    V = list(map(tuple, V))
    for _ in range(k):
        idx = {v: i for i, v in enumerate(V)}
        cache = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = tuple(normalize(((np.array(V[a]) + np.array(V[b])) / 2)[None])[0])
                cache[key] = len(V)
                V.append(m)
            return cache[key]

        G = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            G += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        F = G
    return np.array(V), np.array(F)


def icosahedron():
    p = (1 + 5 ** 0.5) / 2
    V = normalize(np.array([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p],
                            [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]], float))
    return V, ConvexHull(V).simplices


def octahedron():
    V = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    return V, ConvexHull(V).simplices


def voronoi_polys(P):
    sv = SphericalVoronoi(P)
    sv.sort_vertices_of_regions()
    return [sv.vertices[r] for r in sv.regions]


def isea4t(k, m=8):
    V, F = icosahedron()
    n = 2 ** k
    polys, cen = [], []
    for f in F:
        a, b, c = V[f]
        ctr = normalize((a + b + c)[None])[0]
        fr = isea.face_frame(ctr, a)
        X, Y = isea.to_plane(np.array([a, b, c]), fr)
        A2, B2, C2 = (np.array([x, y]) for x, y in zip(X, Y))
        e1, e2 = (B2 - A2) / n, (C2 - A2) / n
        tris = []
        for i in range(n):
            for j in range(n - i):
                P0 = A2 + i * e1 + j * e2
                tris.append([P0, P0 + e1, P0 + e2])
                if i + j < n - 1:
                    tris.append([P0 + e1, P0 + e1 + e2, P0 + e2])
        tris = np.array(tris)  # (t, 3, 2)
        s = np.arange(m) / m
        pts = np.concatenate([tris[:, kk, None] + s[None, :, None] * (tris[:, (kk + 1) % 3, None] - tris[:, kk, None])
                              for kk in range(3)], axis=1)  # (t, 3m, 2)
        S = isea.to_sphere(pts[..., 0], pts[..., 1], fr)
        polys += list(S)
        g = tris.mean(axis=1)
        cen.append(isea.to_sphere(g[:, 0], g[:, 1], fr))
    return polys, np.concatenate(cen)


def isea4h(k, m=6):
    """ISEA4H resolution k: hexagons (and 12 pentagons) of the triangular lattice with
    n = 2^k intervals per face edge in the ISEA plane, i.e. the planar Voronoi cells of the
    lattice points (boundary = segments from edge midpoints to triangle centroids), mapped to
    the sphere face by face (cells on face edges are unions of pieces from 2 or 5 faces)."""
    V, F = icosahedron()
    n = 2 ** k
    s = np.arange(m) / m
    key_of, cen, bnd = {}, [], []
    for f in F:
        a, b, c = V[f]
        fr = isea.face_frame(normalize((a + b + c)[None])[0], a)
        X, Y = isea.to_plane(np.array([a, b, c]), fr)
        A2, B2, C2 = (np.array([x, y]) for x, y in zip(X, Y))
        e1, e2 = (B2 - A2) / n, (C2 - A2) / n
        tris, lab = [], []
        for i in range(n):
            for j in range(n - i):
                tris.append([(i, j), (i + 1, j), (i, j + 1)])
                if i + j < n - 1:
                    tris.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
        tris = np.array(tris)                      # (t, 3, 2) lattice coords
        P = A2 + tris[..., :1] * e1 + tris[..., 1:] * e2   # (t, 3, 2) planar
        g = P.mean(axis=1)                         # centroids
        mids = 0.5 * (P + np.roll(P, -1, axis=1))  # mid of edge (k, k+1)
        # segment from mid of edge k to g, m points (mid included, g excluded)
        seg = mids[:, :, None, :] + s[None, None, :, None] * (g[:, None, None, :] - mids[:, :, None, :])
        Sseg = isea.to_sphere(seg[..., 0], seg[..., 1], fr)      # (t, 3, m, 3)
        Sg = isea.to_sphere(g[:, 0], g[:, 1], fr)                 # (t, 3)
        # lattice vertices on the sphere
        lat = np.unique(tris.reshape(-1, 2), axis=0)
        Lp = A2 + lat[:, :1] * e1 + lat[:, 1:] * e2
        Ls = isea.to_sphere(Lp[:, 0], Lp[:, 1], fr)
        idx = {}
        for (i, j), p in zip(map(tuple, lat), Ls):
            kk = tuple(np.round(p * 1e7).astype(np.int64))
            if kk not in key_of:
                key_of[kk] = len(cen)
                cen.append(p)
                bnd.append([])
            idx[(i, j)] = key_of[kk]
        for t in range(len(tris)):
            for v in range(3):
                cell = idx[tuple(tris[t, v])]
                # vertex v touches edges v (v,v+1) and v-1 (v-1,v)
                bnd[cell].append(Sseg[t, v])
                bnd[cell].append(Sseg[t, (v - 1) % 3])
                bnd[cell].append(Sg[t][None])
    cen = np.array(cen)
    polys = []
    for c, parts in zip(cen, bnd):
        p = np.concatenate(parts)
        _, u = np.unique(np.round(p * 1e9), axis=0, return_index=True)
        p = p[np.sort(u)]
        a0 = np.array([0., 0., 1.]) if abs(c[2]) < 0.9 else np.array([1., 0., 0.])
        ex = normalize(np.cross(a0, c)[None])[0]
        ey = np.cross(c, ex)
        ang = np.arctan2(p @ ey, p @ ex)
        polys.append(p[np.argsort(ang)])
    return polys, cen


rows = []

# ---------------- triangles
V, F = dggs._tables()
L = 9
T = V[F[L]]
rows.append(metrics(f"QEAS triangles (level {L})", "triangle", "2", list(T), T.sum(axis=1)))

Vi, Fi = midpoint_mesh(*icosahedron(), 5)
rows.append(metrics("Icosahedral midpoint (class I) k=5", "triangle", "4", list(Vi[Fi]), Vi[Fi].sum(axis=1)))

Vo, Fo = midpoint_mesh(*octahedron(), 6)
rows.append(metrics("HTM (octahedral midpoint) k=6", "triangle", "4", list(Vo[Fo]), Vo[Fo].sum(axis=1)))

polys, cen = isea4t(5)
rows.append(metrics("ISEA4T k=5", "triangle", "4", polys, cen, "Snyder projection; edges densified"))

# ---------------- hexagons (point-centred)
L = 10
P = V[: F[L].max() + 1]
rows.append(metrics(f"QEAS hexagons (level {L})", "hexagon", "4", voronoi_polys(P), P,
                    "Voronoi of vertices, even level"))

dggs.set_exact_level(0)  # midpoint split below the 60 roots (no equal-area split)
Tm = dggs.vertices_many(dggs.ids_at_level(L)).reshape(-1, 3)
Pm = np.unique(np.round(Tm, 12), axis=0)
dggs.set_exact_level(12)
rows.append(metrics(f"Class II, midpoint bisection (level {L})", "hexagon", "4", voronoi_polys(Pm), Pm,
                    "same topology as QEAS, midpoint split"))

Vi6, _ = midpoint_mesh(*icosahedron(), 6)
rows.append(metrics("Class I geodesic k=6", "hexagon", "4", voronoi_polys(Vi6), Vi6,
                    "Voronoi of icosahedral midpoint grid"))

polys, cen = isea4h(6)
rows.append(metrics("ISEA4H k=6", "hexagon", "4", polys, cen,
                    "Snyder projection; walls densified"))

import h3  # noqa: E402
cells = [c for r0 in h3.get_res0_cells() for c in h3.cell_to_children(r0, 3)]
polys = [lonlat_to_xyz(np.array(h3.cell_to_boundary(c))[:, 1], np.array(h3.cell_to_boundary(c))[:, 0]) for c in cells]
ll = np.array([h3.cell_to_latlng(c) for c in cells])
rows.append(metrics("H3 res 3", "hexagon", "7", polys, lonlat_to_xyz(ll[:, 1], ll[:, 0])))

# ---------------- quadrilaterals
import s2sphere  # noqa: E402
polys, cen = [], []
cid, end = s2sphere.CellId.begin(6), s2sphere.CellId.end(6)
while cid != end:
    cell = s2sphere.Cell(cid)
    polys.append(normalize(np.array([[cell.get_vertex(i)[j] for j in range(3)] for i in range(4)])))
    pt = cid.to_point()
    cen.append([pt[0], pt[1], pt[2]])
    cid = cid.next()
rows.append(metrics("S2 level 6", "quadrilateral", "4", polys, cen))

from rhealpixdggs.dggs import RHEALPixDGGS  # noqa: E402
from rhealpixdggs.ellipsoids import Ellipsoid  # noqa: E402
dg = RHEALPixDGGS(ellipsoid=Ellipsoid(R=1), N_side=3, max_areal_resolution=1e-12)
polys, cen = [], []
for cell in dg.grid(4):
    b = np.array(cell.boundary(n=8, plane=False))
    polys.append(lonlat_to_xyz(b[:, 0], b[:, 1]))
    c = cell.centroid(plane=False)
    cen.append(lonlat_to_xyz(np.array([c[0]]), np.array([c[1]]))[0])
rows.append(metrics("rHEALPix res 4", "quadrilateral", "9", polys, cen, "edges densified"))

polys, cen = [], []
step, kk = 2.0, 6
for lat in np.arange(-90, 90, step):
    for lon in np.arange(-180, 180, step):
        lo = np.linspace(lon, lon + step, kk)
        rl = np.concatenate([lo, lo[::-1]])
        ra = np.concatenate([np.full(kk, float(lat)), np.full(kk, lat + step)])
        p = lonlat_to_xyz(rl, ra)
        keep = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > 1e-12
        polys.append(p[keep])
        cen.append(lonlat_to_xyz(np.array([lon + step / 2]), np.array([lat + step / 2]))[0])
rows.append(metrics("Lat-lon 2 deg", "quadrilateral", "4", polys, cen, "reference; parallels densified"))

keys = list(rows[0].keys())
with open(OUT / "dggs_evaluation.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
