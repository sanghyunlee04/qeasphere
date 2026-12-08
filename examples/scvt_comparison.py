"""Comparison with spherical centroidal Voronoi tessellations (SCVT, Lloyd iteration).

SCVT generators are the standard quasi-uniform meshes of global models such as
MPAS (Du et al., 2003; Ringler et al., 2008). They are obtained iteratively:
every generator is moved to the (spherical, constant-density) centroid of its
Voronoi cell until the generators converge.

Usage:  python examples/scvt_comparison.py [max_iterations]
Writes results/scvt.csv: mesh ratio and run time of SCVT started from the
Fibonacci lattice and from random points, at the point counts of the even
icosahedral levels, recorded along the iteration, together with QEAS.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import SphericalVoronoi

from qeasphere import fibonacci_sphere, mesh_ratio, random_sphere
from qeasphere.geometry import normalize, triangle_area
from qeasphere.refine import refine

MAX_IT = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
CHECK = sorted({0, 10, 30, 100, 300, 1000, 3000, MAX_IT} & set(range(MAX_IT + 1)))
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def lloyd_step(x):
    """Move every generator to the centroid of its spherical Voronoi cell."""
    sv = SphericalVoronoi(x)
    sv.sort_vertices_of_regions()
    lens = np.fromiter((len(r) for r in sv.regions), int, len(sv.regions))
    idx = np.concatenate(sv.regions)
    nxt = np.concatenate([np.roll(r, -1) for r in sv.regions])
    owner = np.repeat(np.arange(len(x)), lens)
    g, a, b = x[owner], sv.vertices[idx], sv.vertices[nxt]
    w = triangle_area(g, a, b)
    # centroid of a small spherical triangle ~ mean of its corners (normalised afterwards)
    c = np.zeros_like(x)
    np.add.at(c, owner, w[:, None] * (g + a + b))
    new = normalize(c)
    return new, float(np.max(np.linalg.norm(new - x, axis=1)))


rows = []
for lv in (3, 5, 7, 9):
    q, _ = refine("icosahedron", "B" * (lv - 1))
    n = len(q)
    t0 = time.perf_counter()
    refine("icosahedron", "B" * (lv - 1))
    tq = time.perf_counter() - t0
    rows.append({"method": "QEAS ico (even bisections)", "start": "", "N": n, "iterations": 0,
                 "gamma": mesh_ratio(q), "seconds": tq, "max_move": ""})
    print(rows[-1], flush=True)
    for start, x0 in (("fibonacci", fibonacci_sphere(n)), ("random", random_sphere(n, seed=1))):
        x = x0.copy()
        t0 = time.perf_counter()
        move = np.nan
        for it in range(MAX_IT + 1):
            if it in CHECK:
                el = time.perf_counter() - t0
                rows.append({"method": "SCVT (Lloyd)", "start": start, "N": n, "iterations": it,
                             "gamma": mesh_ratio(x), "seconds": el, "max_move": move})
                print(rows[-1], flush=True)
                t0 += time.perf_counter() - t0 - el  # exclude the mesh-ratio evaluation
            if it == MAX_IT:
                break
            x, move = lloyd_step(x)

with open(OUT / "scvt.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
