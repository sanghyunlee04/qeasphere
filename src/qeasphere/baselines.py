"""Reference point sets for comparison."""

from __future__ import annotations

import numpy as np


def fibonacci_sphere(n: int) -> np.ndarray:
    """Spherical Fibonacci lattice with ``n`` points (Gonzalez, 2010)."""
    i = np.arange(n)
    golden = (1 + 5**0.5) / 2
    z = 1 - (2 * i + 1) / n
    r = np.sqrt(1 - z * z)
    theta = 2 * np.pi * i / golden
    return np.column_stack([r * np.cos(theta), r * np.sin(theta), z])


def healpix_centers(nside: int) -> np.ndarray:
    """HEALPix pixel centres (ring scheme), N = 12 * nside**2 (Gorski et al., 2005)."""
    zs, phis = [], []
    for i in range(1, 4 * nside):
        if i < nside:  # north polar cap
            j = np.arange(1, 4 * i + 1)
            z = np.full(j.size, 1 - i * i / (3.0 * nside * nside))
            phi = np.pi / (2 * i) * (j - 0.5)
        elif i <= 3 * nside:  # equatorial belt
            j = np.arange(1, 4 * nside + 1)
            s = (i - nside + 1) % 2
            z = np.full(j.size, 4.0 / 3 - 2.0 * i / (3 * nside))
            phi = np.pi / (2 * nside) * (j - s / 2.0)
        else:  # south polar cap
            ip = 4 * nside - i
            j = np.arange(1, 4 * ip + 1)
            z = np.full(j.size, -(1 - ip * ip / (3.0 * nside * nside)))
            phi = np.pi / (2 * ip) * (j - 0.5)
        zs.append(z)
        phis.append(phi)
    z, phi = np.concatenate(zs), np.concatenate(phis)
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def random_sphere(n: int, seed: int | None = 0) -> np.ndarray:
    """Independent uniformly random points."""
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def lat_lon_grid(step_deg: float) -> np.ndarray:
    """Cell centres of a regular latitude-longitude grid."""
    lat = np.radians(np.arange(-90 + step_deg / 2, 90, step_deg))
    lon = np.radians(np.arange(-180 + step_deg / 2, 180, step_deg))
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return np.column_stack(
        [(np.cos(la) * np.cos(lo)).ravel(), (np.cos(la) * np.sin(lo)).ravel(), np.sin(la).ravel()]
    )
