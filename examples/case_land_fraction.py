"""Case study: global land fraction estimated by sampling a land mask on global grids.

Data: Natural Earth 1:50m land polygons (public domain),
      https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_50m_land.geojson
Usage:  python examples/case_land_fraction.py <path/to/ne_50m_land.geojson> [rotations]
Writes results/land_fraction.csv.

The land mask is a set of polygons in (longitude, latitude). Its exact area on
the unit sphere is obtained with Green's theorem, int int cos(phi) dphi dlam =
-oint sin(phi) dlam, integrated exactly along every straight (lon, lat) edge.
Each grid estimates the land fraction from the land/ocean value at its cell
centres (equal weights, or cell-area weights where stated). To separate the
grid from the particular position of the coastlines, the land mask is rotated
by random rotations and the root-mean-square error over the rotations is
reported, together with the error of the unrotated grid.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from shapely.geometry import shape
from shapely.geometry.polygon import orient

from qeasphere import fibonacci_sphere, healpix_centers
from qeasphere.refine import refine

SRC = Path(sys.argv[1])
NROT = int(sys.argv[2]) if len(sys.argv) > 2 else 20
OUT = Path("results")
OUT.mkdir(exist_ok=True)


# ---------------- land mask and its exact spherical area ----------------
def ring_area(coords):
    """-oint sin(phi) dlam along a closed (lon, lat) ring in degrees (CCW positive)."""
    c = np.radians(np.asarray(coords)[:, :2])
    lam1, phi1 = c[:-1, 0], c[:-1, 1]
    dlam, dphi = np.diff(c[:, 0]), np.diff(c[:, 1])
    phi2 = phi1 + dphi
    flat = np.abs(dphi) < 1e-14
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(flat, np.sin(phi1) * dlam, dlam / np.where(flat, 1, dphi) * (np.cos(phi1) - np.cos(phi2)))
    return -float(np.sum(s))


polys = []
for feat in json.load(open(SRC, encoding="utf-8"))["features"]:
    g = shape(feat["geometry"])
    polys.extend(g.geoms if g.geom_type == "MultiPolygon" else [g])
polys = [orient(p, sign=1.0) for p in polys]
land_area = sum(ring_area(p.exterior.coords) - sum(-ring_area(h.coords) for h in p.interiors) for p in polys)
TRUE = land_area / (4 * np.pi)
land = shapely.MultiPolygon(polys)
shapely.prepare(land)
print(f"exact land fraction (unit sphere, Natural Earth 1:50m) = {TRUE:.6f}", flush=True)


def to_lonlat(xyz):
    return np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))


def lonlat_to_xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def is_land(xyz):
    lon, lat = to_lonlat(xyz)
    return shapely.contains_xy(land, lon, lat)


ROTS = Rotation.random(NROT, random_state=20261207)


# ---------------- grids: (name, family, centres, weights or None) ----------------
def grids():
    for lv in range(6, 14):
        v, _ = refine("icosahedron", "B" * (lv - 1))
        yield f"QEAS ico L{lv}", "QEAS (this study)", v, None
    for k in (5, 7, 9, 11):
        v, _ = refine("icosahedron", "B" * k + "S")
        yield f"QEAS ico B^{k}S", "QEAS (this study)", v, None
    for lv in range(6, 14):
        n = 2 + 30 * 2 ** (lv - 1)
        yield f"Fibonacci {n}", "Fibonacci lattice", fibonacci_sphere(n), None
    for nside in (8, 16, 32, 64, 100):
        yield f"HEALPix nside {nside}", "HEALPix", healpix_centers(nside), None
    for step in (10, 5, 2.5, 2, 1, 0.5):
        lat = np.arange(-90 + step / 2, 90, step)
        lon = np.arange(-180 + step / 2, 180, step)
        LO, LA = np.meshgrid(lon, lat)
        xyz = lonlat_to_xyz(LO.ravel(), LA.ravel())
        w = np.cos(np.radians(LA.ravel()))
        yield f"Lat-lon {step:g} deg", "Lat-lon, unweighted", xyz, None
        yield f"Lat-lon {step:g} deg (cos-weighted)", "Lat-lon, area-weighted", xyz, w
    try:
        import h3
        for res in (1, 2, 3, 4):
            cells = [c for r0 in h3.get_res0_cells() for c in h3.cell_to_children(r0, res)]
            ll = np.array([h3.cell_to_latlng(c) for c in cells])
            xyz = lonlat_to_xyz(ll[:, 1], ll[:, 0])
            w = np.array([h3.cell_area(c, unit="rads^2") for c in cells])
            yield f"H3 res {res}", "H3, unweighted", xyz, None
            yield f"H3 res {res} (area-weighted)", "H3, area-weighted", xyz, w
    except ImportError:
        print("h3 not installed")
    try:
        from rhealpixdggs.dggs import RHEALPixDGGS
        from rhealpixdggs.ellipsoids import Ellipsoid
        dg = RHEALPixDGGS(ellipsoid=Ellipsoid(R=1), N_side=3, max_areal_resolution=1e-12)
        for res in (2, 3, 4):
            c = np.array([cell.centroid(plane=False) for cell in dg.grid(res)])
            yield f"rHEALPix res {res}", "rHEALPix", lonlat_to_xyz(c[:, 0], c[:, 1]), None
    except Exception as exc:  # noqa: BLE001
        print("rHEALPix skipped:", exc)


rows = []
for name, family, xyz, w in grids():
    w = np.ones(len(xyz)) if w is None else w / w.mean()

    def est(p):
        return float(np.mean(w * is_land(p)))

    e0 = est(xyz) - TRUE
    errs = np.array([est(R.apply(xyz)) - TRUE for R in ROTS])
    row = {"grid": name, "family": family, "N": len(xyz), "error_unrotated": e0,
           "rms_error": float(np.sqrt(np.mean(errs**2))), "mean_error": float(errs.mean()),
           "true_fraction": TRUE}
    rows.append(row)
    print({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

with open(OUT / "land_fraction.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
