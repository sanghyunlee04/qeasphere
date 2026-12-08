"""Moving high-resolution region: SCVT regenerated from scratch at every step.

Usage:  python examples/moving_region_regen.py [iterations]
Writes results/moving_region_regen.csv. Same track and density as
moving_region.py; at every step the SCVT generators start from points sampled
from the new density and are moved by `iterations` (default 300) Lloyd
iterations, as in Table 3. The number of points is that of the QEAS grid at
step 0 (8990).
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from qeasphere.adaptive import tanh_density

sys.path.insert(0, str(Path(__file__).parent))
from adaptive_vs_scvt import evaluate, lloyd_step, sample  # noqa: E402

OUT = Path("results")
ITS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
Q, RADIUS, WIDTH, N, STEPS = 4.0, 10.0, 4.0, 8990, 12
TRACK = [(140.0 - 15.0 * s / STEPS, 15.0 + 20.0 * s / STEPS) for s in range(STEPS + 1)]


def shared_fraction(new, old):
    ko = {tuple(r) for r in np.round(old * 1e12).astype(np.int64)}
    return float(np.mean([tuple(r) in ko for r in np.round(new * 1e12).astype(np.int64)]))


def track_error(x, centre):
    from scipy.spatial import ConvexHull
    f = ConvexHull(x).simplices
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    L = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    s, k = np.zeros(len(x)), np.zeros(len(x))
    for j in (0, 1):
        np.add.at(s, e[:, j], L)
        np.add.at(k, e[:, j], 1)
    h = s / k
    c = x[h <= np.quantile(h, 0.10)].mean(axis=0)
    c /= np.linalg.norm(c)
    lon, lat = np.radians(centre)
    t = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return float(np.degrees(np.arccos(np.clip(c @ t, -1, 1))))


rows, prev = [], None
for step, centre in enumerate(TRACK):
    rho = tanh_density(centre_lonlat=centre, radius_deg=RADIUS, width_deg=WIDTH, ratio=Q)
    t0 = time.perf_counter()
    x = sample(rho, N, seed=step + 1)
    for _ in range(ITS):
        x, _ = lloyd_step(x, rho)
    ts = time.perf_counter() - t0
    row = {"step": step, "lon": centre[0], "lat": centre[1], "method": f"SCVT regenerated, {ITS} it.",
           "iterations": ITS, "N": len(x), "seconds": ts,
           "shared": shared_fraction(x, prev) if prev is not None else np.nan,
           "displacement_deg": np.nan, "track_error_deg": track_error(x, centre), **evaluate(x, rho)}
    rows.append(row)
    print(row, flush=True)
    prev = x

with open(OUT / "moving_region_regen.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
