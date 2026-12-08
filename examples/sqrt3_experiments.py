"""Experiments for the sqrt(3) refinement: icosahedral B^(2k) S and B^(2k) S S families.

Usage:  python examples/sqrt3_experiments.py [max_energy_points]
Writes results/sqrt3.csv (family, bisections, sqrt3 steps, N, gamma, triangle
area max/min, c_rsz for N <= max_energy_points).
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

from qeasphere import log_energy, mesh_ratio, smale_reference
from qeasphere.geometry import triangle_area
from qeasphere.refine import refine

MAX_E = int(sys.argv[1]) if len(sys.argv) > 1 else 31000
MAX_N = 500000
OUT = Path("results")
OUT.mkdir(exist_ok=True)

rows = []
for s_steps in (1, 2):
    for k in range(0, 14, 2):
        ops = "B" * k + "S" * s_steps
        v, f = refine("icosahedron", ops)
        if len(v) > MAX_N:
            break
        area = triangle_area(v[f[:, 0]], v[f[:, 1]], v[f[:, 2]])
        row = {"family": "icosahedron+" + "S" * s_steps, "bisections": k, "sqrt3": s_steps,
               "N": len(v), "gamma": mesh_ratio(v), "area_ratio": float(area.max() / area.min()),
               "area_cv": float(area.std() / area.mean())}
        if len(v) <= MAX_E:
            row["c_rsz"] = (log_energy(v) - smale_reference(len(v), "rsz")) / math.log(len(v))
        rows.append(row)
        print(row, flush=True)

keys = ["family", "bisections", "sqrt3", "N", "gamma", "area_ratio", "area_cv", "c_rsz"]
with open(OUT / "sqrt3.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
