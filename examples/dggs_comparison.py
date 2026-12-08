"""Cell area and shape distortion of quasi-equal area grids versus common DGGS.

Requires: h3, s2sphere, rhealpixdggs (optional comparisons).
Usage:  python examples/dggs_comparison.py
Writes results/dggs_cells.csv (one row per grid) .

Metrics (computed on the unit sphere, cells as spherical polygons):
  area_cv      std(area) / mean(area)
  area_range   max(area) / min(area)
  ipq_mean     mean isoperimetric quotient 4*pi*A / P^2 (1 for a circle)
  ipq_cv       std(ipq) / mean(ipq)
"""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial import SphericalVoronoi

from qeasphere import mesh_ratio, subdivide
from qeasphere.geometry import arc_length, normalize, triangle_area
from qeasphere.refine import refine

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def lonlat_to_xyz(lon_deg, lat_deg):
    lon, lat = np.radians(lon_deg), np.radians(lat_deg)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def polygon_metrics(poly):
    """Area and perimeter of a convex spherical polygon (vertices in order, great-circle edges)."""
    c = normalize(poly.mean(axis=0))
    nxt = np.roll(poly, -1, axis=0)
    area = float(np.sum(triangle_area(np.repeat(c[None], len(poly), 0), poly, nxt)))
    perim = float(np.sum(arc_length(poly, nxt)))
    return area, perim


def summarize(name, family, polys, centres, note=""):
    areas, perims = np.array([polygon_metrics(p) for p in polys]).T
    ipq = 4 * np.pi * areas / perims**2
    row = {
        "grid": name, "family": family, "cells": len(polys),
        "total_area_over_4pi": areas.sum() / (4 * np.pi),
        "area_cv": areas.std() / areas.mean(), "area_range": areas.max() / areas.min(),
        "ipq_mean": ipq.mean(), "ipq_cv": ipq.std() / ipq.mean(),
        "centre_mesh_ratio": mesh_ratio(normalize(np.asarray(centres))), "note": note,
    }
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


rows = []

# --- quasi-equal area subdivision: nested triangles (no reshaping) ---
for level in (9, 11):
    m = subdivide("icosahedron", level)
    rows.append(summarize(f"QEAS triangles L{level}", "this study", list(m.vertices[m.faces]),
                          m.face_centers(), "nested equal-area triangles"))

# --- quasi-equal area subdivision: Voronoi cells of the vertices (point-centred cells) ---
for label, (v, _) in (("QEAS ico B^8 (Voronoi)", refine("icosahedron", "B" * 8)),
                      ("QEAS ico B^8+S (Voronoi)", refine("icosahedron", "B" * 8 + "S"))):
    sv = SphericalVoronoi(v)
    sv.sort_vertices_of_regions()
    polys = [sv.vertices[r] for r in sv.regions]
    rows.append(summarize(label, "this study", polys, v, "Voronoi cells of vertices"))

# --- latitude-longitude grid (cells bounded by meridians and parallels) ---
for step in (2.0, 1.0):
    polys, cen = [], []
    for lat in np.arange(-90, 90, step):
        for lon in np.arange(-180, 180, step):
            # densify parallels so that the great-circle polygon follows them
            k = 8
            lo = np.linspace(lon, lon + step, k)
            ring_lon = np.concatenate([lo, [lon + step], lo[::-1], [lon]])
            ring_lat = np.concatenate([np.full(k, lat), [lat + step], np.full(k, lat + step), [lat]])
            p = lonlat_to_xyz(ring_lon, ring_lat)
            keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12])
            polys.append(p[keep])
            cen.append(lonlat_to_xyz(np.array([lon + step / 2]), np.array([lat + step / 2]))[0])
    rows.append(summarize(f"Lat-lon {step:g} deg", "reference", polys, cen))

# --- H3 ---
try:
    import h3
    for res in (2, 3):
        cells = [c for r0 in h3.get_res0_cells() for c in h3.cell_to_children(r0, res)]
        polys = []
        for c in cells:
            b = np.array(h3.cell_to_boundary(c))  # (lat, lng)
            polys.append(lonlat_to_xyz(b[:, 1], b[:, 0]))
        ll = np.array([h3.cell_to_latlng(c) for c in cells])
        rows.append(summarize(f"H3 res {res}", "DGGS", polys, lonlat_to_xyz(ll[:, 1], ll[:, 0])))
except ImportError:
    print("h3 not installed")

# --- S2 ---
try:
    import s2sphere
    for level in (5, 6):
        polys, cen = [], []
        start = s2sphere.CellId.begin(level)
        end = s2sphere.CellId.end(level)
        cid = start
        while cid != end:
            cell = s2sphere.Cell(cid)
            polys.append(np.array([[cell.get_vertex(i)[j] for j in range(3)] for i in range(4)]))
            pt = cid.to_point()
            cen.append([pt[0], pt[1], pt[2]])
            cid = cid.next()
        rows.append(summarize(f"S2 level {level}", "DGGS", [normalize(p) for p in polys], cen))
except ImportError:
    print("s2sphere not installed")

# --- rHEALPix (edges are not great circles: densified boundary) ---
try:
    from rhealpixdggs.dggs import RHEALPixDGGS
    from rhealpixdggs.ellipsoids import Ellipsoid
    dg = RHEALPixDGGS(ellipsoid=Ellipsoid(R=1), N_side=3, max_areal_resolution=1e-12)  # unit sphere
    for res in (3, 4):
        polys, cen = [], []
        for cell in dg.grid(res):
            b = cell.boundary(n=12, plane=False)  # (lon, lat) in degrees
            b = np.array(b)
            polys.append(lonlat_to_xyz(b[:, 0], b[:, 1]))
            c = cell.centroid(plane=False)
            cen.append(lonlat_to_xyz(np.array([c[0]]), np.array([c[1]]))[0])
        rows.append(summarize(f"rHEALPix res {res}", "DGGS", polys, cen, "densified boundary"))
except Exception as exc:  # noqa: BLE001
    print("rHEALPix skipped:", exc)

keys = ["grid", "family", "cells", "total_area_over_4pi", "area_cv", "area_range", "ipq_mean", "ipq_cv", "centre_mesh_ratio", "note"]
with open(OUT / "dggs_cells.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
