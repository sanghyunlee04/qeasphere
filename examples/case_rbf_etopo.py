"""Case study: global RBF interpolation of topography from scattered nodes.

Data: ETOPO1 ice surface (Amante and Eakins, 2009), subsampled to 6 arc-minutes
      from NOAA ERDDAP dataset 'etopo180':
      https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude[(-90.0):6:(90.0)][(-180.0):6:(180.0)]
Usage:  python examples/case_rbf_etopo.py <etopo.nc> [alpha] [rotations]
Writes results/rbf_etopo.csv.

For each node set, the field (topography in km, or a smooth analytic test
function) is sampled at the nodes and interpolated globally with
  * a Gaussian kernel exp(-(eps r)^2), eps = alpha / h, h = sqrt(4 pi / N);
  * the cubic polyharmonic kernel r^3 with a linear polynomial,
where r is the chordal distance. The error is measured at 100,000 random
points; the node set is rotated randomly to average over the field position.
The condition number of the interpolation matrix is computed from its
eigenvalues (the matrices are symmetric).
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import netcdf_file
from scipy.linalg import eigvalsh, solve
from scipy.spatial.transform import Rotation

from qeasphere import fibonacci_sphere, healpix_centers, mesh_ratio
from qeasphere.metrics import separation_distance
from qeasphere.refine import refine

SRC = Path(sys.argv[1])
ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
NROT = int(sys.argv[3]) if len(sys.argv) > 3 else 3
OUT = Path("results")
OUT.mkdir(exist_ok=True)

# ---------------- fields ----------------
nc = netcdf_file(SRC, "r", mmap=False)
lat = nc.variables["latitude"].data.astype(float)
lon = nc.variables["longitude"].data.astype(float)
alt = nc.variables["altitude"].data.astype(float) / 1000.0  # km
topo = RegularGridInterpolator((lat, lon), alt)


def to_lonlat(xyz):
    return np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))


def f_topo(xyz):
    lo, la = to_lonlat(xyz)
    return topo(np.column_stack([la, lo]))


def f_smooth(xyz):
    """Smooth test function: sum of Gaussian bumps (Fasshauer-type) on the sphere."""
    centres = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-0.6, -0.6, 0.53]], float)
    centres /= np.linalg.norm(centres, axis=1)[:, None]
    w = np.array([1.0, -0.8, 0.6, 0.9])
    return sum(wk * np.exp(-4 * np.sum((xyz - c) ** 2, axis=1)) for wk, c in zip(w, centres))


FIELDS = {"topography": f_topo, "smooth": f_smooth}
rng = np.random.default_rng(1)
EVAL = rng.normal(size=(100000, 3))
EVAL /= np.linalg.norm(EVAL, axis=1)[:, None]
ROTS = Rotation.random(NROT, random_state=7)


# ---------------- kernels ----------------
def dist(a, b):
    return np.sqrt(np.maximum(2.0 - 2.0 * a @ b.T, 0.0))


def gauss_system(x, eps):
    return np.exp(-(eps * dist(x, x)) ** 2)


def cubic_system(x):
    n = len(x)
    p = np.hstack([np.ones((n, 1)), x])
    a = np.zeros((n + 4, n + 4))
    a[:n, :n] = dist(x, x) ** 3
    a[:n, n:] = p
    a[n:, :n] = p.T
    return a


def evaluate(kind, x, coef, y, eps=None):
    out = np.empty(len(y))
    for s in range(0, len(y), 5000):
        yb = y[s:s + 5000]
        d = dist(yb, x)
        if kind == "gaussian":
            out[s:s + 5000] = np.exp(-(eps * d) ** 2) @ coef
        else:
            n = len(x)
            out[s:s + 5000] = d**3 @ coef[:n] + coef[n] + yb @ coef[n + 1:]
    return out


# ---------------- node sets ----------------
def node_sets():
    q = {"QEAS ico B^6": refine("icosahedron", "B" * 6)[0],
         "QEAS tet B^9": refine("tetrahedron", "B" * 9)[0],
         "QEAS ico B^6S": refine("icosahedron", "B" * 6 + "S")[0],
         "QEAS ico B^8": refine("icosahedron", "B" * 8)[0]}
    for name, v in q.items():
        yield name, "QEAS (this study)", v
    for v in q.values():
        yield f"Fibonacci {len(v)}", "Fibonacci lattice", fibonacci_sphere(len(v))
    for nside in (13, 16, 22, 25):
        yield f"HEALPix nside {nside}", "HEALPix", healpix_centers(nside)
    try:
        import h3
        cells = [c for r0 in h3.get_res0_cells() for c in h3.cell_to_children(r0, 2)]
        ll = np.radians(np.array([h3.cell_to_latlng(c) for c in cells]))
        yield "H3 res 2", "H3", np.column_stack([np.cos(ll[:, 0]) * np.cos(ll[:, 1]),
                                                 np.cos(ll[:, 0]) * np.sin(ll[:, 1]), np.sin(ll[:, 0])])
    except ImportError:
        pass
    try:
        from rhealpixdggs.dggs import RHEALPixDGGS
        from rhealpixdggs.ellipsoids import Ellipsoid
        dg = RHEALPixDGGS(ellipsoid=Ellipsoid(R=1), N_side=3, max_areal_resolution=1e-12)
        c = np.radians(np.array([cell.centroid(plane=False) for cell in dg.grid(3)]))
        yield "rHEALPix res 3", "rHEALPix", np.column_stack([np.cos(c[:, 1]) * np.cos(c[:, 0]),
                                                            np.cos(c[:, 1]) * np.sin(c[:, 0]), np.sin(c[:, 1])])
    except Exception as exc:  # noqa: BLE001
        print("rHEALPix skipped:", exc)


rows = []
for name, family, x in node_sets():
    t0 = time.perf_counter()
    n = len(x)
    eps = ALPHA / np.sqrt(4 * np.pi / n)
    row = {"grid": name, "family": family, "N": n, "gamma": mesh_ratio(x),
           "separation_over_h": separation_distance(x) / np.sqrt(4 * np.pi / n), "alpha": ALPHA}
    ag = gauss_system(x, eps)
    lam = eigvalsh(ag)
    row["cond_gaussian"] = float(lam.max() / max(lam.min(), 1e-300))
    ac = cubic_system(x)
    lam = np.abs(eigvalsh(ac))
    row["cond_cubic"] = float(lam.max() / lam.min())
    for fname, f in FIELDS.items():
        for kind, a in (("gaussian", ag), ("cubic", ac)):
            rms, mx = [], []
            for R in ROTS:
                # rotating the nodes is equivalent to rotating the field
                xr = R.apply(x)
                rhs = f(xr)
                if kind == "cubic":
                    rhs = np.concatenate([rhs, np.zeros(4)])
                coef = solve(a, rhs, assume_a="sym")
                e = evaluate(kind, xr, coef, EVAL, eps) - f(EVAL)
                rms.append(np.sqrt(np.mean(e**2)))
                mx.append(np.abs(e).max())
            row[f"rms_{fname}_{kind}"] = float(np.mean(rms))
            row[f"max_{fname}_{kind}"] = float(np.mean(mx))
    row["seconds"] = time.perf_counter() - t0
    rows.append(row)
    print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

with open(OUT / f"rbf_etopo_alpha{ALPHA:g}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
