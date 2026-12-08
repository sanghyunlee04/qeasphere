"""Experiments for the manuscript: mesh ratio, Smale's constant and run time.

Usage:  python examples/paper_experiments.py [max_energy_points]
Writes results/uniformity_all.csv, results/timing.csv. The log energy is
O(N^2) and is evaluated only up to ``max_energy_points`` (default 31,000).
"""

import csv
import math
import sys
import time
from pathlib import Path

from qeasphere import (
    expected_counts,
    fibonacci_sphere,
    healpix_centers,
    log_energy,
    mesh_ratio,
    smale_reference,
    subdivide,
)

MAX_E = int(sys.argv[1]) if len(sys.argv) > 1 else 31000
OUT = Path("results")
OUT.mkdir(exist_ok=True)

rows = []


def record(family, level, parity, pts):
    n = len(pts)
    row = {"family": family, "level": level, "parity": parity, "N": n, "gamma": mesh_ratio(pts)}
    if n <= MAX_E:
        v = log_energy(pts)
        for key, ref in (("c_rsz", "rsz"), ("c_conj", True), ("c_trunc", False)):
            row[key] = (v - smale_reference(n, ref)) / math.log(n)
    rows.append(row)
    print(row, flush=True)


# Quasi-equal area subdivision: vertices at every level
for solid, max_level in (("icosahedron", 15), ("tetrahedron", 17)):
    for level in range(1, max_level + 1):
        bis = level - 1
        record(solid, level, "even" if bis % 2 == 0 else "odd", subdivide(solid, level).vertices)

# Fibonacci lattice at the same N as the subdivision levels, plus HEALPix
ns = sorted({r["N"] for r in rows})
for n in ns:
    record("fibonacci", "", "", fibonacci_sphere(n))
for nside in (2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 64, 80, 100, 128):
    record("healpix", nside, "", healpix_centers(nside))

keys = ["family", "level", "parity", "N", "gamma", "c_rsz", "c_conj", "c_trunc"]
with open(OUT / "uniformity_all.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

# Run time per level (best of 3 below 10^5 faces)
trows = []
for solid, max_level in (("icosahedron", 16), ("tetrahedron", 18)):
    for level in range(3, max_level + 1):
        reps = 3 if expected_counts(solid, level)[1] < 100000 else 1
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            m = subdivide(solid, level)
            times.append(time.perf_counter() - t0)
        trows.append({"family": solid, "level": level, "faces": m.n_faces, "seconds": min(times)})
        print(trows[-1], flush=True)
with open(OUT / "timing.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["family", "level", "faces", "seconds"])
    w.writeheader()
    w.writerows(trows)
