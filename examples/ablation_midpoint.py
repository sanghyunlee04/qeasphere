"""Ablation: equal-area bisection (Lee and Mortari, 2017) versus geodesic midpoint
bisection inside the same hierarchical refinement.

Usage:  python examples/ablation_midpoint.py
Writes results/ablation_uniform.csv, results/ablation_variable.csv and
results/ablation_moving.csv. Only the position of the split point differs
between the two variants; seed, split side, conforming closure, mass
threshold and obtuse-triangle reshaping are identical.

  uniform   every triangle bisected L times (L = 6..12): N, mesh ratio,
            CV and max/min of triangle areas;
  constant  constant density with target N* (threshold 1.05 m*): how many
            points the refinement produces and whether it stays uniform;
  variable  tanh density of Section 4 (q = 4, 8; N* = 8000);
  moving    the moving region of moving_region.py (q = 4).
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from qeasphere.adaptive import adaptive_refine, tanh_density
from qeasphere.geometry import triangle_area

sys.path.insert(0, str(Path(__file__).parent))
from adaptive_vs_scvt import evaluate  # noqa: E402

OUT = Path("results")
SPLITS = ("area", "midpoint")


def const(x):
    return np.ones(len(x))


def area_stats(V, F):
    a = triangle_area(V[F[:, 0]], V[F[:, 1]], V[F[:, 2]])
    return {"area_cv": float(a.std() / a.mean()), "area_maxmin": float(a.max() / a.min())}


def shared_fraction(new, old):
    ko = {tuple(r) for r in np.round(old * 1e12).astype(np.int64)}
    return float(np.mean([tuple(r) in ko for r in np.round(new * 1e12).astype(np.int64)]))


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- uniform levels
rows = []
for split in SPLITS:
    for L in range(4, 13):
        # tiny threshold: every triangle is refined in every pass; L passes
        V, F = adaptive_refine("icosahedron", const, 10, split=split, tol=-0.999999,
                               max_passes=L)
        r = {"split": split, "bisections": L + 1, "N": len(V), **area_stats(V, F)}
        r["gamma"] = evaluate(V, const)["gamma_rho"]
        rows.append(r)
        print(r, flush=True)
write("ablation_uniform.csv", rows)

# ---------------------------------------------------------------- constant density, target N
rows = []
for split in SPLITS:
    for n in (2000, 8000, 32000):
        V, F = adaptive_refine("icosahedron", const, n, split=split)
        r = {"split": split, "n_target": n, "N": len(V), **area_stats(V, F),
             **evaluate(V, const)}
        rows.append(r)
        print(r, flush=True)
write("ablation_constant.csv", rows)

# ---------------------------------------------------------------- variable resolution
rows = []
for split in SPLITS:
    for q in (2.0, 4.0, 8.0):
        rho = tanh_density(ratio=q)
        t0 = time.perf_counter()
        V, F = adaptive_refine("icosahedron", rho, 8000, split=split)
        ts = time.perf_counter() - t0
        r = {"split": split, "q": q, "N": len(V), "seconds": ts, **evaluate(V, rho)}
        rows.append(r)
        print(r, flush=True)
write("ablation_variable.csv", rows)

# ---------------------------------------------------------------- moving region
STEPS = 12
TRACK = [(140.0 - 15.0 * s / STEPS, 15.0 + 20.0 * s / STEPS) for s in range(STEPS + 1)]
rows = []
for split in SPLITS:
    prev = None
    for step, centre in enumerate(TRACK):
        rho = tanh_density(centre_lonlat=centre, radius_deg=10.0, width_deg=4.0, ratio=4.0)
        V, F = adaptive_refine("icosahedron", rho, 8000, split=split)
        r = {"split": split, "step": step, "N": len(V),
             "shared": shared_fraction(V, prev) if prev is not None else np.nan, **evaluate(V, rho)}
        rows.append(r)
        print(r, flush=True)
        prev = V
write("ablation_moving.csv", rows)
