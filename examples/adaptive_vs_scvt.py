"""Variable-resolution meshes: local quasi-equal area refinement versus density-weighted SCVT.

Usage:  python examples/adaptive_vs_scvt.py [max_iterations]
Writes results/adaptive_vs_scvt.csv.

Both point sets are triangulated by their spherical Delaunay triangulation
(convex hull) and evaluated with
  * gamma_rho  density-scaled mesh ratio: max over triangles of R_t sqrt(rho_t)
               divided by min over edges of L_e sqrt(rho_e) (R: circumradius,
               L: edge length); equals the mesh ratio for constant density;
  * spacing_cv coefficient of variation of h_i sqrt(rho_i), h_i the mean
               length of the Delaunay edges at vertex i (0 = spacing follows
               the target exactly);
  * ratio      mean spacing outside / inside the high-resolution region;
  * angles     smallest and largest Delaunay angle.
SCVT generators start from points sampled from rho (rejection sampling) and
are moved to the rho-weighted centroids of their Voronoi cells (Lloyd).
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, SphericalVoronoi

from qeasphere.adaptive import adaptive_refine, tanh_density
from qeasphere.geometry import normalize, triangle_angles, triangle_area

MAX_IT = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 1000
CHECK = sorted({0, 10, 30, 100, 300, 1000, 3000, MAX_IT} & set(range(MAX_IT + 1)))
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def evaluate(x, rho):
    hull = ConvexHull(x)
    f = hull.simplices
    # orient outward
    flip = np.einsum("ij,ij->i", x[f[:, 0]], np.cross(x[f[:, 1]], x[f[:, 2]])) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    n = normalize(np.cross(b - a, c - a))
    R = np.linalg.norm(a - n, axis=1)  # chordal circumradius
    rt = rho(normalize(a + b + c))
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    L = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    re = rho(normalize(x[e[:, 0]] + x[e[:, 1]]))
    gamma = np.max(R * np.sqrt(rt)) / np.min(L * np.sqrt(re))
    s = np.zeros(len(x))
    k = np.zeros(len(x))
    np.add.at(s, e[:, 0], L)
    np.add.at(s, e[:, 1], L)
    np.add.at(k, e[:, 0], 1)
    np.add.at(k, e[:, 1], 1)
    h = s / k
    r = rho(x)
    sc = h * np.sqrt(r)
    inside, outside = r > 0.9 * r.max(), r < 1.1 * r.min()
    ang = np.degrees(triangle_angles(a, b, c))
    return {"gamma_rho": float(gamma), "spacing_cv": float(sc.std() / sc.mean()),
            "ratio": float(h[outside].mean() / h[inside].mean()),
            "min_angle": float(ang.min()), "max_angle": float(ang.max())}


def lloyd_step(x, rho):
    sv = SphericalVoronoi(x)
    sv.sort_vertices_of_regions()
    lens = np.fromiter((len(r) for r in sv.regions), int, len(sv.regions))
    idx = np.concatenate(sv.regions)
    nxt = np.concatenate([np.roll(r, -1) for r in sv.regions])
    owner = np.repeat(np.arange(len(x)), lens)
    g, a, b = x[owner], sv.vertices[idx], sv.vertices[nxt]
    cen = normalize(g + a + b)
    w = triangle_area(g, a, b) * rho(cen) ** 2  # CVT: spacing ~ weight**(-1/4)
    c = np.zeros_like(x)
    np.add.at(c, owner, w[:, None] * cen)
    new = normalize(c)
    return new, float(np.max(np.linalg.norm(new - x, axis=1)))


def sample(rho, n, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    while sum(len(o) for o in out) < n:
        p = rng.normal(size=(4 * n, 3))
        p /= np.linalg.norm(p, axis=1)[:, None]
        keep = rng.random(len(p)) < rho(p)  # rho <= 1
        out.append(p[keep])
    return np.vstack(out)[:n]



if __name__ == "__main__":
    rows = []
    for ratio in (4.0, 8.0):
        rho = tanh_density(ratio=ratio)
        t0 = time.perf_counter()
        v, _ = adaptive_refine("icosahedron", rho, 8000, split="area")
        tq = time.perf_counter() - t0
        row = {"method": "QEAS local refinement", "ratio_target": ratio, "N": len(v), "iterations": 0,
               "seconds": tq, **evaluate(v, rho)}
        rows.append(row)
        print(row, flush=True)
        x = sample(rho, len(v))
        t0 = time.perf_counter()
        for it in range(MAX_IT + 1):
            if it in CHECK:
                el = time.perf_counter() - t0
                row = {"method": "SCVT (density-weighted Lloyd)", "ratio_target": ratio, "N": len(x),
                       "iterations": it, "seconds": el, **evaluate(x, rho)}
                rows.append(row)
                print(row, flush=True)
                t0 = time.perf_counter() - el
            if it == MAX_IT:
                break
            x, _ = lloyd_step(x, rho)

    with open(OUT / "adaptive_vs_scvt.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
