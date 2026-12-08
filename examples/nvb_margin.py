"""Newest-vertex property of the quasi-equal area subdivision at all levels.

Usage:  python examples/nvb_margin.py [max_exact_level]   (default 16, about 1 GB of memory)
Writes results/nvb_margin.csv.

1. Exact geometry (equal-area splits) up to ``max_exact_level``: for every
   triangle, the margin by which the angle at the newest vertex exceeds the two
   other angles; the minimum per level, and the largest spherical excess.
2. Planar continuation: below the exact levels the triangles are nearly planar
   and the equal-area split point tends to the midpoint of the side. Newest-
   vertex bisection of a planar triangle at the midpoints generates only four
   similarity classes (Sewell 1972; Mitchell 1991, 2016), so continuing every
   triangle of a level by planar midpoint bisection over a few levels gives the
   angles of all its descendants in the limit. The minimum margin of this
   continuation is reported, from levels 12, 14 and 16, and compared with the
   exact margins of the following levels.
"""

import csv
import sys
from pathlib import Path

import numpy as np

from qeasphere import dggs
from qeasphere.geometry import triangle_angles

L_MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 16
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def margins(ang):
    return ang[:, 0] - np.maximum(ang[:, 1], ang[:, 2])


def planar(ang_deg):
    """Planar triangles (v0 newest, v1, v2) with the given angles (normalised to 180 deg)."""
    a = np.radians(ang_deg)
    a = a / a.sum(axis=1, keepdims=True) * np.pi
    l1 = np.sin(a[:, 2]) / np.sin(a[:, 0])  # |v1 v0| for |v1 v2| = 1
    v0 = np.stack([l1 * np.cos(a[:, 1]), l1 * np.sin(a[:, 1])], axis=1)
    v1 = np.zeros_like(v0)
    v2 = np.column_stack([np.ones(len(a)), np.zeros(len(a))])
    return np.stack([v0, v1, v2], axis=1)


def planar_angles(T):
    def at(p, q, r):
        u, w = q - p, r - p
        c = (u * w).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(w, axis=-1)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))
    return np.stack([at(T[:, 0], T[:, 1], T[:, 2]), at(T[:, 1], T[:, 2], T[:, 0]),
                     at(T[:, 2], T[:, 0], T[:, 1])], axis=1)


def planar_nvb(T):
    d = 0.5 * (T[:, 1] + T[:, 2])
    return np.concatenate([np.stack([d, T[:, 0], T[:, 1]], 1), np.stack([d, T[:, 2], T[:, 0]], 1)])


dggs.set_exact_level(L_MAX)
V, F = dggs._tables()
rows, angles = [], {}
for k, f in enumerate(F):
    ang = np.degrees(triangle_angles(V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]))
    m = margins(ang)
    rows.append({"level": k, "triangles": len(f), "newest_is_largest": bool((m > 0).all()),
                 "min_margin_exact_deg": float(m.min()), "max_excess_deg": float((ang.sum(1) - 180).max())})
    if k in (12, 14, 16):
        angles[k] = ang
    print(rows[-1], flush=True)

for k0, ang in angles.items():
    T = planar(ang)
    for depth in range(1, 5):
        T = planar_nvb(T)
        m = float(margins(planar_angles(T)).min())
        lev = k0 + depth
        if lev < len(rows):
            rows[lev][f"min_margin_planar_from_{k0}"] = m
        else:
            rows.append({"level": lev, f"min_margin_planar_from_{k0}": m})
        print(f"planar continuation from level {k0}, level {lev}: min margin {m:.4f}", flush=True)
        if len(T) > 4e6:
            break

keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(OUT / "nvb_margin.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
