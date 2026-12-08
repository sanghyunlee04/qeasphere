"""Case study: a variable-resolution DGGS cell set following Typhoon Hinnamnor (2022).

Data (public, not included in the repository):
  * JMA RSMC Tokyo best track, bst_all.zip (storm 2211, HINNAMNOR),
    https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/besttrack.html
  * NOAA OISST v2.1 daily sea surface temperature, 0.25 deg, 2022-08-27 to 2022-09-10,
    10-45 N, 115-150 E, from the ERDDAP dataset ncdcOisst21Agg_LonPM180:
    https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.nc?sst[(2022-08-27T12:00:00Z):1:(2022-09-10T12:00:00Z)][(0.0)][(10.0):1:(45.0)][(115.0):1:(150.0)]

Usage:  python examples/case_typhoon.py <bst_all.txt> <oisst_hinnamnor.nc>
Writes results/typhoon_hinnamnor.csv (one row per 6-hourly track point).

At every track point with a 30-kt wind radius, the cell set is refined around
the storm centre (radius: longest 30-kt wind radius, q = 8, about 16,000
cells): cells of about 0.2 deg inside the wind field, about 1.6 deg elsewhere
For each step we report
  * the representation error of the SST anomaly (SST minus the pre-storm SST of
    27 August) inside the wind field, when each 0.25-deg value is replaced by
    the mean over its cell, for the cell set, for a uniform grid with about
    the same number of cells (level 8) and for a uniform grid at the finest
    level of the cell set (level 14);
  * the largest cooling seen by each grid;
  * the update of the cell set: identifiers kept, time of transfer_map;
  * the global integral of a cell-average field carried along the whole track,
    once by the exact transfer through the hierarchy and once by resampling at
    the new cell centres (the usual remapping of a moving mesh); the change of
    the integral is given relative to the integral of the absolute value.
"""

import csv
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from qeasphere import dggs
from qeasphere.adaptive import tanh_density
from qeasphere.geometry import normalize, triangle_area

Q, N_TARGET, WIDTH, L_UNI, L_FINE = 8.0, 8000, 0.5, 8, 14
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def read_track(path, storm="2211"):
    """6-hourly points with a 30-kt radius: (time, lon, lat, r30 in degrees)."""
    rows, on = [], False
    for line in open(path):
        if line.startswith("66666"):
            on = line.split()[1] == storm
            continue
        if not on:
            continue
        p = line.split()
        t = datetime.strptime("20" + p[0], "%Y%m%d%H").replace(tzinfo=timezone.utc)
        if t.hour % 6 or len(p) < 11:
            continue
        lat, lon = int(p[3]) / 10, int(p[4]) / 10
        r30_nm = int(p[9][1:])  # direction digit + longest radius (nautical miles)
        rows.append((t, lon, lat, r30_nm / 60.0))
    return rows


def lonlat_xyz(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def leaves_of(points_ids_fine, leaves, cache):
    out = np.empty(len(points_ids_fine), dtype=object)
    for i, c in enumerate(points_ids_fine):
        c = int(c)
        if c not in cache:
            cache[c] = dggs._leaf_ancestor(c, leaves)
        out[i] = cache[c]
    return out


def cell_means(cell_of_point, values, weights):
    s, w = {}, {}
    for c, v, a in zip(cell_of_point, values, weights):
        if np.isfinite(v):
            s[c] = s.get(c, 0.0) + a * v
            w[c] = w.get(c, 0.0) + a
    return {c: s[c] / w[c] for c in s}


def main(bst, nc):
    track = read_track(bst)
    f = netcdf_file(nc, "r", mmap=False)
    sst = f.variables["sst"][:, 0].astype(float)
    sst[sst < -5] = np.nan
    days = [datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=float(s))
            for s in f.variables["time"][:]]
    lat, lon = f.variables["latitude"][:].astype(float), f.variables["longitude"][:].astype(float)
    LO, LA = np.meshgrid(lon, lat)
    P = lonlat_xyz(LO.ravel(), LA.ravel())
    wgt = np.cos(np.radians(LA.ravel()))
    base = sst[0].ravel()  # 27 August, before the storm

    def anomaly(t):
        x = (t - days[0]).total_seconds() / 86400.0
        i = min(int(np.floor(x)), len(days) - 2)
        a = x - i
        return ((1 - a) * sst[i] + a * sst[i + 1]).ravel() - base

    ids_fine = dggs.cells_from_points(P, 16)
    ids_uni = dggs.cells_from_points(P, L_UNI)
    ids_l14 = dggs.cells_from_points(P, L_FINE)

    rows, prev, carried, resampled, I0, I0abs = [], None, None, None, None, None
    for step, (t, clon, clat, r30) in enumerate(track):
        rho = tanh_density(centre_lonlat=(clon, clat), radius_deg=r30, width_deg=WIDTH, ratio=Q)
        t0 = time.perf_counter()
        cells = dggs.adaptive_cells(rho, N_TARGET)
        t_grid = time.perf_counter() - t0
        ids = sorted(cells)
        T = dggs.cell_vertices_mixed(ids)
        area = dict(zip(ids, triangle_area(T[:, 0], T[:, 1], T[:, 2])))
        cen = dict(zip(ids, normalize(T.sum(axis=1))))
        levels = [dggs.level(c) for c in ids]

        v = anomaly(t)
        inside = (np.degrees(np.arccos(np.clip(P @ lonlat_xyz(clon, clat), -1, 1))) <= r30) & np.isfinite(v)
        row = {"time": t.strftime("%Y-%m-%d %H:%M"), "lon": clon, "lat": clat, "r30_deg": r30,
               "cells": len(ids), "min_level": min(levels), "max_level": max(levels),
               "seconds_grid": t_grid, "data_points_inside": int(inside.sum()),
               "data_min_anomaly": float(v[inside].min())}
        for name, cop in (("set", leaves_of(ids_fine, cells, {})), ("uniform8", ids_uni), ("uniform14", ids_l14)):
            cm = cell_means(cop, v, wgt)
            rec = np.array([cm[c] for c in cop[inside]])
            row[f"rms_{name}"] = float(np.sqrt(np.average((v[inside] - rec) ** 2, weights=wgt[inside])))
            row[f"min_anomaly_{name}"] = float(rec.min())

        # field carried along the track: cell means of the anomaly at the first step
        if prev is None:
            cop = leaves_of(ids_fine, cells, {})
            cm = cell_means(cop, np.nan_to_num(v), wgt)
            carried = {c: cm.get(c, 0.0) for c in ids}
            resampled = dict(carried)
            I0 = sum(area[c] * carried[c] for c in ids)
            I0abs = sum(area[c] * abs(carried[c]) for c in ids)
        else:
            t0 = time.perf_counter()
            tm = dggs.transfer_map(prev, cells)
            t_map = time.perf_counter() - t0
            new_c = {}
            for c, (kind, ref) in tm.items():
                if kind in ("same", "child_of"):
                    new_c[c] = carried[ref]
                else:
                    w = np.array([prev_area[x] for x in ref])
                    new_c[c] = float(np.dot(w, [carried[x] for x in ref]) / w.sum())
            # resampling: value of the old cell that contains the new cell centre
            old_fine = dggs.cells_from_points(np.array([cen[c] for c in ids]), 20)
            new_r = {c: resampled[dggs._leaf_ancestor(int(o), prev)] for c, o in zip(ids, old_fine)}
            carried, resampled = new_c, new_r
            kinds = [k for k, _ in tm.values()]
            row.update(kept=kinds.count("same") / len(ids), seconds_map=t_map)
        row["integral_transfer_rel"] = abs(sum(area[c] * carried[c] for c in ids) - I0) / I0abs
        row["integral_resample_rel"] = abs(sum(area[c] * resampled[c] for c in ids) - I0) / I0abs
        rows.append(row)
        print({k: (f"{x:.4g}" if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
        prev, prev_area = cells, area

    keys = list(rows[-1].keys())
    with open(OUT / "typhoon_hinnamnor.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
