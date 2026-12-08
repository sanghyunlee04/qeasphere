"""Figure for the Typhoon Hinnamnor case: (a) cell set and SST anomaly at one time,
(b) largest cooling seen by each grid, (c) change of the carried integral.

Usage:  python examples/make_typhoon_figure.py <bst_all.txt> <oisst_hinnamnor.nc> <output_dir>
(run case_typhoon.py first for results/typhoon_hinnamnor.csv)
"""

import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from scipy.io import netcdf_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from case_typhoon import N_TARGET, Q, WIDTH, cell_means, leaves_of, lonlat_xyz, read_track  # noqa: E402

from qeasphere import dggs  # noqa: E402
from qeasphere.adaptive import tanh_density  # noqa: E402

BLUE, ORANGE, MUTED, INK = "#2a78d6", "#eb6834", "#6b6a64", "#1f1f1e"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
bst, nc, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
SNAP = "2022-09-05 00:00"

track = read_track(bst)
f = netcdf_file(nc, "r", mmap=False)
sst = f.variables["sst"][:, 0].astype(float)
sst[sst < -5] = np.nan
days = [datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=float(s)) for s in f.variables["time"][:]]
lat, lon = f.variables["latitude"][:].astype(float), f.variables["longitude"][:].astype(float)
LO, LA = np.meshgrid(lon, lat)
P = lonlat_xyz(LO.ravel(), LA.ravel())
wgt = np.cos(np.radians(LA.ravel()))

t, clon, clat, r30 = next(p for p in track if p[0].strftime("%Y-%m-%d %H:%M") == SNAP)
x = (t - days[0]).total_seconds() / 86400.0
i = int(np.floor(x))
v = ((1 - (x - i)) * sst[i] + (x - i) * sst[i + 1]).ravel() - sst[0].ravel()
rho = tanh_density(centre_lonlat=(clon, clat), radius_deg=r30, width_deg=WIDTH, ratio=Q)
cells = dggs.adaptive_cells(rho, N_TARGET)
cm = cell_means(leaves_of(dggs.cells_from_points(P, 16), cells, {}), v, wgt)

fig = plt.figure(figsize=(7.2, 3.1))
ax = fig.add_axes([0.0, 0.08, 0.42, 0.86])
ids = sorted(cells)
T = dggs.cell_vertices_mixed(ids)
ll = np.stack([np.degrees(np.arctan2(T[..., 1], T[..., 0])), np.degrees(np.arcsin(T[..., 2]))], axis=-1)
# cells smaller than the 0.25-deg data spacing may hold no data point: use the value at the cell centre
g = ll.mean(axis=1)
ix = np.clip(np.rint((g[:, 0] - lon[0]) / 0.25).astype(int), 0, len(lon) - 1)
iy = np.clip(np.rint((g[:, 1] - lat[0]) / 0.25).astype(int), 0, len(lat) - 1)
V = v.reshape(len(lat), len(lon))
vals = np.array([cm.get(c, V[j, i]) for c, i, j in zip(ids, ix, iy)])
keep = (ll[..., 0].min(axis=1) >= 115) & (ll[..., 0].max(axis=1) <= 150) & (ll[..., 1].min(axis=1) >= 10) & np.isfinite(vals)
norm = plt.Normalize(-5, 0)
pc = PolyCollection(ll[keep], array=vals[keep], cmap="Blues_r", norm=norm, edgecolors="face", linewidths=0.05)
ax.set_facecolor("#d9d8d2")  # land and cells without SST data
ax.add_collection(pc)
tl = np.array([(p[1], p[2]) for p in track])
k = [p[0] for p in track].index(t)
ax.plot(tl[k:, 0], tl[k:, 1], color=ORANGE, lw=0.8, ls=":")
ax.plot(tl[: k + 1, 0], tl[: k + 1, 1], color=ORANGE, lw=1.2)
ax.plot(tl[: k + 1, 0], tl[: k + 1, 1], "o", color=ORANGE, ms=1.8)
a = np.linspace(0, 2 * np.pi, 200)
ax.plot(clon + r30 * np.cos(a) / np.cos(np.radians(clat)), clat + r30 * np.sin(a), color=INK, lw=0.8, ls="--")
ax.set_xlim(118, 140)
ax.set_ylim(17, 40)
ax.set_aspect(1 / np.cos(np.radians(28)))
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
cb = fig.colorbar(pc, ax=ax, shrink=0.75, pad=0.02)
cb.set_label("SST change since 27 Aug (°C)")
ax.set_title(f"(a) Cell set and SST change, {SNAP} UTC", fontsize=8)

rows = list(csv.DictReader(open("results/typhoon_hinnamnor.csv")))
tt = [datetime.strptime(r["time"], "%Y-%m-%d %H:%M") for r in rows]
h = np.array([(s - tt[0]).total_seconds() / 86400 for s in tt])

ax = fig.add_axes([0.55, 0.18, 0.18, 0.7])
ax.plot(h, [float(r["data_min_anomaly"]) for r in rows], color=MUTED, lw=2.4, label="OISST, 0.25°")
ax.plot(h, [float(r["min_anomaly_set"]) for r in rows], color=BLUE, lw=1.2, label="Cell set, ~17,000")
ax.plot(h, [float(r["min_anomaly_uniform8"]) for r in rows], color=ORANGE, lw=1.2, ls="--",
        label="Uniform, 15,360")
ax.set_xlabel("Days from 28 Aug")
ax.set_ylabel("Largest cooling (°C)")
ax.legend(fontsize=6, loc="lower left", handlelength=1.5)
ax.set_title("(b) Cold wake", fontsize=8)

ax = fig.add_axes([0.83, 0.18, 0.17, 0.7])
ax.semilogy(h[1:], [max(float(r["integral_resample_rel"]), 1e-17) for r in rows[1:]], color=ORANGE, lw=1.2,
            label="Resampling")
ax.semilogy(h[1:], [max(float(r["integral_transfer_rel"]), 1e-17) for r in rows[1:]], color=BLUE, lw=1.2,
            label="Identifiers")
ax.set_ylim(1e-17, 1e-1)
ax.set_xlabel("Days from 28 Aug")
ax.set_ylabel("Change of integral")
ax.legend(fontsize=6, loc="center right", handlelength=1.5)
ax.set_title("(c) Carried field", fontsize=8)

for ext in ("pdf", "png"):
    fig.savefig(out / f"Figure_typhoon.{ext}", dpi=300, bbox_inches="tight")
print("saved", out / "Figure_typhoon.pdf")
