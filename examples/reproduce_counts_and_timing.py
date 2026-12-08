"""Vertex/face counts and run time per level (Table 3 of the manuscript).

Usage:  python examples/reproduce_counts_and_timing.py [max_level]
Writes results/counts_timing.csv
"""

import csv
import sys
import time
from pathlib import Path

from qeasphere import expected_counts, subdivide

max_level = int(sys.argv[1]) if len(sys.argv) > 1 else 15
out = Path("results")
out.mkdir(exist_ok=True)

rows = []
for solid in ("tetrahedron", "octahedron", "icosahedron"):
    for level in range(max_level + 1):
        repeats = 3 if level < 13 else 1
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            mesh = subdivide(solid, level)
            best = min(best, time.perf_counter() - t0)
        assert (mesh.n_vertices, mesh.n_faces) == expected_counts(solid, level)
        rows.append([solid, level, mesh.n_vertices, mesh.n_faces, f"{best:.6f}"])
        print(f"{solid:12s} level {level:2d}  v={mesh.n_vertices:8d}  f={mesh.n_faces:8d}  {best:8.4f} s")

with open(out / "counts_timing.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["solid", "level", "vertices", "faces", "seconds"])
    w.writerows(rows)
