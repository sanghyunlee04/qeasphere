"""Moving high-resolution region as a sequence of DGGS cell sets.

Usage:  python examples/moving_region_dggs.py
Writes results/moving_region_dggs.csv.

Same track and density as moving_region.py (12 steps, q = 4, r0 = 10 deg,
w = 4 deg, N* = 8000). Each grid is a conforming set of cell identifiers of
mixed levels. Between steps the update is reported as identifier sets: cells
kept, cells refined (new cell inside an old one) and cells coarsened (new cell
containing old ones). A cell-average field is transferred through these
relations (copy to children, area-weighted mean to parents); the global
integral is conserved to rounding because the cells are nested exactly.
"""

import csv
import time
from pathlib import Path

import numpy as np

from qeasphere import dggs
from qeasphere.adaptive import tanh_density
from qeasphere.geometry import normalize, triangle_area

OUT = Path("results")
Q, RADIUS, WIDTH, N_TARGET, STEPS = 4.0, 10.0, 4.0, 8000, 12
TRACK = [(140.0 - 15.0 * s / STEPS, 15.0 + 20.0 * s / STEPS) for s in range(STEPS + 1)]


def areas(ids):
    T = dggs.cell_vertices_mixed(ids)
    return triangle_area(T[:, 0], T[:, 1], T[:, 2])


def field(ids):
    T = dggs.cell_vertices_mixed(ids)
    c = normalize(T.sum(axis=1))
    return np.sin(3 * c[:, 0]) + c[:, 2] ** 2


rows, prev, val = [], None, None
for step, centre in enumerate(TRACK):
    rho = tanh_density(centre_lonlat=centre, radius_deg=RADIUS, width_deg=WIDTH, ratio=Q)
    t0 = time.perf_counter()
    cells = dggs.adaptive_cells(rho, N_TARGET)
    t_grid = time.perf_counter() - t0
    ids = sorted(cells)
    A = areas(ids)
    row = {"step": step, "lon": centre[0], "lat": centre[1], "cells": len(ids),
           "max_level": max(map(dggs.level, ids)), "seconds_grid": t_grid}
    if prev is None:
        val = dict(zip(ids, field(ids)))
    else:
        t0 = time.perf_counter()
        tm = dggs.transfer_map(prev, cells)
        t_map = time.perf_counter() - t0
        old_area = dict(zip(sorted(prev), areas(sorted(prev))))
        integral_old = sum(old_area[c] * val[c] for c in prev)
        new_val = {}
        for c, (kind, ref) in tm.items():
            if kind in ("same", "child_of"):
                new_val[c] = val[ref]
            else:
                w = np.array([old_area[x] for x in ref])
                new_val[c] = float(np.dot(w, [val[x] for x in ref]) / w.sum())
        new_area = dict(zip(ids, A))
        integral_new = sum(new_area[c] * new_val[c] for c in cells)
        kinds = [k for k, _ in tm.values()]
        row.update(kept=kinds.count("same") / len(ids), refined=kinds.count("child_of"),
                   coarsened=kinds.count("parent_of"),
                   removed=len(prev - cells), added=len(cells - prev),
                   seconds_map=t_map, integral_rel_change=abs(integral_new / integral_old - 1))
        val = new_val
    rows.append(row)
    print(row, flush=True)
    prev = cells

keys = ["step", "lon", "lat", "cells", "max_level", "seconds_grid", "kept", "refined", "coarsened",
        "removed", "added", "seconds_map", "integral_rel_change"]
with open(OUT / "moving_region_dggs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in keys})
