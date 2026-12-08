"""Icosahedral Snyder Equal Area (ISEA) projection on one icosahedron face
(Snyder 1992), unit sphere, used to build the ISEA4T reference grid.

A face is described by its centre ``c`` and one vertex ``v``. Spherical
coordinates on the face are the angular distance ``z`` from ``c`` and the
azimuth ``Az`` measured from the direction of ``v``. The planar face is an
equilateral triangle centred at the origin with a vertex on the +y axis; the
mapping is equal area and maps the face boundary onto the triangle boundary.
"""

from __future__ import annotations

import numpy as np

G_RAD = np.radians(37.37736814)  # centre-to-vertex arc of the icosahedron (g)
GA = np.radians(36.0)            # spherical angle at a vertex in triangle centre-vertex-edge (G)
TH = np.radians(30.0)            # planar angle at a vertex (theta)
RP = np.sqrt(4 * np.pi / (15 * np.sqrt(3) * np.tan(G_RAD) ** 2))  # R'/R, planar face area = pi/5
RV = RP * np.tan(G_RAD)          # planar circumradius
SECTOR = 2 * np.pi / 3


def _local_forward(az, z):
    """(rho, az') for az in [0, 120 deg)."""
    q = np.arctan2(np.tan(G_RAD), np.cos(az) + np.sin(az) / np.tan(TH))
    H = np.arccos(np.sin(az) * np.sin(GA) * np.cos(G_RAD) - np.cos(az) * np.cos(GA))
    AG = az + GA + H - np.pi
    azp = np.arctan2(2 * AG, RP ** 2 * np.tan(G_RAD) ** 2 - 2 * AG / np.tan(TH))
    dp = RP * np.tan(G_RAD) / (np.cos(azp) + np.sin(azp) / np.tan(TH))
    f = dp / (2 * RP * np.sin(q / 2))
    return 2 * RP * f * np.sin(z / 2), azp, f


def forward(az, z):
    """Planar (x, y) of points with azimuth ``az`` and distance ``z`` (radians)."""
    az = np.mod(az, 2 * np.pi)
    k = np.floor(az / SECTOR)
    rho, azp, _ = _local_forward(az - k * SECTOR, z)
    azp = azp + k * SECTOR
    return rho * np.sin(azp), rho * np.cos(azp)


def inverse(x, y, iters: int = 60):
    """(az, z) of planar points (vectorised; bisection on the azimuth)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = np.hypot(x, y)
    azp = np.mod(np.arctan2(x, y), 2 * np.pi)
    k = np.floor(azp / SECTOR)
    a = azp - k * SECTOR
    lo, hi = np.zeros_like(a), np.full_like(a, SECTOR)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, m, _ = _local_forward(mid, np.zeros_like(mid))
        lo, hi = np.where(m < a, mid, lo), np.where(m < a, hi, mid)
    az = 0.5 * (lo + hi)
    _, _, f = _local_forward(az, np.zeros_like(az))
    z = 2 * np.arcsin(np.clip(rho / (2 * RP * f), -1, 1))
    return az + k * SECTOR, z


def face_frame(c, v):
    c = c / np.linalg.norm(c)
    ey = v - (v @ c) * c
    ey /= np.linalg.norm(ey)
    ex = np.cross(ey, c)
    return c, ex, ey


def to_sphere(x, y, frame):
    c, ex, ey = frame
    az, z = inverse(x, y)
    return (np.cos(z)[..., None] * c + np.sin(z)[..., None]
            * (np.sin(az)[..., None] * ex + np.cos(az)[..., None] * ey))


def to_plane(p, frame):
    c, ex, ey = frame
    p = np.atleast_2d(p)
    z = np.arccos(np.clip(p @ c, -1, 1))
    az = np.arctan2(p @ ex, p @ ey)
    return forward(az, z)
