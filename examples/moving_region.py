"""Moving high-resolution region: regenerated QEAS refinement versus warm-started SCVT.

Usage:  python examples/moving_region.py
Writes results/moving_region.csv.

A circular high-resolution region (tanh density, resolution ratio q = 4)
moves along a track from (140E, 15N) to (125E, 35N) in 12 steps, roughly the
path of a recurving typhoon over 3 days at 6-hour steps. At every step

  * QEAS: the grid is regenerated from scratch by local refinement for the
    new density; because every triangle belongs to the same uniform
    hierarchy, vertices of the previous grid that are still needed are
    reproduced bit for bit;
  * SCVT: the generators of the previous step are moved by k density-weighted
    Lloyd iterations (k = 10, 30 and 100), the usual way to follow a moving region.

Per step the script records run time, the metrics of adaptive_vs_scvt.py,
the fraction of points that coincide with a point of the previous grid
(to 1e-12), and the mean displacement of SCVT generators.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from qeasphere.adaptive import adaptive_refine, tanh_density

sys.path.insert(0, str(Path(__file__).parent))
from adaptive_vs_scvt import evaluate, lloyd_step  # noqa: E402

OUT = Path("results")
Q, RADIUS, WIDTH, N_TARGET, STEPS = 4.0, 10.0, 4.0, 8000, 12
TRACK = [(140.0 - 15.0 * s / STEPS, 15.0 + 20.0 * s / STEPS) for s in range(STEPS + 1)]


def keys(v):
    return {tuple(r) for r in np.round(v * 1e12).astype(np.int64)}


def shared_fraction(new, old):
    ko = keys(old)
    return float(np.mean([tuple(r) in ko for r in np.round(new * 1e12).astype(np.int64)]))


def track_error(x, centre):
    """Angular distance (deg) between the target centre and the centre of the
    densest 10 % of points, measured by mean Delaunay spacing."""
    from scipy.spatial import ConvexHull
    f = ConvexHull(x).simplices
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    L = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    s, k = np.zeros(len(x)), np.zeros(len(x))
    for j in (0, 1):
        np.add.at(s, e[:, j], L)
        np.add.at(k, e[:, j], 1)
    h = s / k
    fine = x[h <= np.quantile(h, 0.10)]
    c = fine.mean(axis=0)
    c /= np.linalg.norm(c)
    lon, lat = np.radians(centre)
    t = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return float(np.degrees(np.arccos(np.clip(c @ t, -1, 1))))


rows = []
prev_q = None
scvt = {}
for step, centre in enumerate(TRACK):
    rho = tanh_density(centre_lonlat=centre, radius_deg=RADIUS, width_deg=WIDTH, ratio=Q)
    t0 = time.perf_counter()
    v, _ = adaptive_refine("icosahedron", rho, N_TARGET, split="area")
    tq = time.perf_counter() - t0
    row = {"step": step, "lon": centre[0], "lat": centre[1], "method": "QEAS regenerated",
           "iterations": 0, "N": len(v), "seconds": tq,
           "shared": shared_fraction(v, prev_q) if prev_q is not None else np.nan,
           "displacement_deg": np.nan, "track_error_deg": track_error(v, centre), **evaluate(v, rho)}
    rows.append(row)
    print(row, flush=True)
    prev_q = v

    if step == 0:
        # common, well-converged SCVT start: QEAS grid + 100 Lloyd iterations
        x = v.copy()
        for _ in range(100):
            x, _ = lloyd_step(x, rho)
        for k in (10, 30, 100):
            scvt[k] = x.copy()
        for k in (10, 30, 100):
            row = {"step": 0, "lon": centre[0], "lat": centre[1], "method": f"SCVT warm start, {k} it.",
                   "iterations": 100, "N": len(x), "seconds": np.nan, "shared": np.nan,
                   "displacement_deg": np.nan, "track_error_deg": track_error(x, centre), **evaluate(x, rho)}
            rows.append(row)
            print(row, flush=True)
        continue

    for k in (10, 30, 100):
        x0 = scvt[k]
        x = x0.copy()
        t0 = time.perf_counter()
        for _ in range(k):
            x, _ = lloyd_step(x, rho)
        ts = time.perf_counter() - t0
        disp = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", x, x0), -1, 1)))
        row = {"step": step, "lon": centre[0], "lat": centre[1], "method": f"SCVT warm start, {k} it.",
               "iterations": k, "N": len(x), "seconds": ts,
               "shared": float(np.mean(disp < 1e-9)), "displacement_deg": float(disp.mean()),
               "track_error_deg": track_error(x, centre), **evaluate(x, rho)}
        rows.append(row)
        print(row, flush=True)
        scvt[k] = x

with open(OUT / "moving_region.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
