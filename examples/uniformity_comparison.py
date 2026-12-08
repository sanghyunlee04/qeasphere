"""Uniformity of the vertex sets versus the spherical Fibonacci lattice.

Reports Smale's constant c with the truncated reference used in Lee & Mortari
(2017) and with the conjectured linear term, plus the mesh ratio
(covering radius / half separation distance).

Usage:  python examples/uniformity_comparison.py [max_points]
Writes results/uniformity.csv. The log energy is O(N^2); the default limit
(20,000 points) runs in about a minute.
"""

import csv
import sys
from pathlib import Path

from qeasphere import expected_counts, fibonacci_sphere, log_energy, mesh_ratio, smale_c, subdivide

max_points = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
out = Path("results")
out.mkdir(exist_ok=True)

rows = []


def evaluate(label, level, points):
    v = log_energy(points)
    row = [
        label,
        level,
        len(points),
        f"{smale_c(points, False, v):.4f}",
        f"{smale_c(points, True, v):.4f}",
        f"{mesh_ratio(points):.4f}",
    ]
    rows.append(row)
    print("  ".join(str(r) for r in row))


for solid in ("tetrahedron", "icosahedron"):
    level = 1
    while expected_counts(solid, level)[0] <= max_points:
        pts = subdivide(solid, level).vertices
        evaluate(solid, level, pts)
        evaluate("fibonacci", "", fibonacci_sphere(len(pts)))
        level += 1

with open(out / "uniformity.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["set", "level", "N", "c_truncated", "c_corrected", "mesh_ratio"])
    w.writerows(rows)
