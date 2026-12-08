"""Density-weighted SCVT started from the QEAS locally refined mesh versus a random start.

Usage:  python examples/scvt_warmstart.py [max_iterations]
Writes results/scvt_warmstart.csv. Metrics as in adaptive_vs_scvt.py. The
rho-weighted centroid of each Voronoi cell is integrated on the fan
triangles (generator, two consecutive cell vertices), each split into four
sub-triangles with rho sampled at their centroids.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import SphericalVoronoi

from qeasphere.adaptive import adaptive_refine, tanh_density
from qeasphere.geometry import normalize, triangle_area

sys.path.insert(0, str(Path(__file__).parent))
from adaptive_vs_scvt import evaluate, sample  # noqa: E402  (module guarded below)

MAX_IT = int(sys.argv[1]) if len(sys.argv) > 1 else 100
CHECK = sorted({0, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300} & set(range(MAX_IT + 1)))
OUT = Path("results")


def lloyd_step(x, rho):
    sv = SphericalVoronoi(x)
    sv.sort_vertices_of_regions()
    lens = np.fromiter((len(r) for r in sv.regions), int, len(sv.regions))
    idx = np.concatenate(sv.regions)
    nxt = np.concatenate([np.roll(r, -1) for r in sv.regions])
    owner = np.repeat(np.arange(len(x)), lens)
    g, a, b = x[owner], sv.vertices[idx], sv.vertices[nxt]
    ga, ab, bg = normalize(g + a), normalize(a + b), normalize(b + g)
    c = np.zeros_like(x)
    for p, q, r in ((g, ga, bg), (ga, a, ab), (bg, ab, b), (ga, ab, bg)):
        cen = normalize(p + q + r)
        # CVT theory: spacing ~ weight**(-1/4) in 2-D, so the Lloyd weight is rho**2
        # for a target point density rho (spacing ~ rho**(-1/2)), as in MPAS.
        w = triangle_area(p, q, r) * rho(cen) ** 2
        np.add.at(c, owner, w[:, None] * cen)
    new = normalize(c)
    return new


rows = []
for ratio in (4.0, 8.0):
    rho = tanh_density(ratio=ratio)
    t0 = time.perf_counter()
    q, _ = adaptive_refine("icosahedron", rho, 8000, split="area")
    tq = time.perf_counter() - t0
    for start, x0, t_init in (("QEAS", q, tq), ("random", sample(rho, len(q)), 0.0)):
        x = x0.copy()
        t0 = time.perf_counter()
        for it in range(MAX_IT + 1):
            if it in CHECK:
                el = time.perf_counter() - t0
                row = {"start": start, "ratio_target": ratio, "N": len(x), "iterations": it,
                       "seconds": t_init + el, **evaluate(x, rho)}
                rows.append(row)
                print(row, flush=True)
                t0 = time.perf_counter() - el
            if it == MAX_IT:
                break
            x = lloyd_step(x, rho)

with open(OUT / "scvt_warmstart.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
