"""Uniformity metrics for point sets and triangle meshes on the unit sphere."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .geometry import triangle_angles, triangle_area

# Conjectured N-coefficient of the minimal logarithmic energy on S^2 for the
# sum over i != j (Betermin & Sandier, 2018; equals the triangular-lattice
# value). Sum over i < j uses half of it.
C_LOG = (
    2 * math.log(2)
    + 0.5 * math.log(2 / 3)
    + 3 * math.log(math.sqrt(math.pi) / math.gamma(1 / 3))
)  # approx. -0.0556


def area_statistics(vertices: np.ndarray, faces: np.ndarray, band: float = 0.025) -> dict:
    """Statistics of triangle areas relative to the mean area."""
    a = triangle_area(*(vertices[faces[:, k]] for k in range(3)))
    r = a / a.mean()
    return {
        "mean_area": float(a.mean()),
        "cv": float(r.std()),
        "min_ratio": float(r.min()),
        "max_ratio": float(r.max()),
        "max_over_min": float(a.max() / a.min()),
        f"within_{band:g}": float(np.mean(np.abs(r - 1) <= band)),
    }


def angle_statistics(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Minimum/maximum interior angles (degrees) and the share of obtuse triangles."""
    ang = np.degrees(triangle_angles(*(vertices[faces[:, k]] for k in range(3))))
    return {
        "min_angle": float(ang.min()),
        "max_angle": float(ang.max()),
        "obtuse_fraction": float(np.mean(ang.max(axis=1) > 90.0)),
    }


def separation_distance(points: np.ndarray, chordal: bool = True) -> float:
    """Smallest distance between two distinct points.

    Euclidean (chordal) distance by default, as in Hardin et al. (2016);
    ``chordal=False`` returns the great-circle distance in radians.
    """
    d, _ = cKDTree(points).query(points, k=2)
    chord = float(d[:, 1].min())
    return chord if chordal else float(2 * np.arcsin(min(chord / 2, 1.0)))


def covering_radius(points: np.ndarray, chordal: bool = True) -> float:
    """Largest distance from any point of the sphere to the nearest point of the set.

    The convex hull of points on the sphere is their spherical Delaunay
    triangulation; the covering radius is the largest circumradius of its
    triangles (each circumcap is empty). Chordal by default.
    """
    hull = ConvexHull(points)
    offsets = -hull.equations[:, 3]  # plane: n . x = offset, n outward unit
    angle = float(np.max(np.arccos(np.clip(offsets, -1.0, 1.0))))
    return float(2 * np.sin(angle / 2)) if chordal else angle


def mesh_ratio(points: np.ndarray) -> float:
    """Mesh ratio gamma = covering radius / separation (Hardin et al., 2016).

    Chordal distances; gamma >= 1/2, smaller is better. Some authors use 2*gamma.
    """
    return covering_radius(points) / separation_distance(points)


def log_energy(points: np.ndarray, block: int = 2048) -> float:
    """Smale's logarithmic energy V = sum_{i<j} log(1 / |x_i - x_j|). O(N^2)."""
    x = np.asarray(points, float)
    n = len(x)
    total = 0.0
    for s in range(0, n, block):
        xi = x[s : s + block]
        g = xi @ x.T  # cosines
        d2 = np.maximum(2.0 - 2.0 * g, 0.0)
        rows = np.arange(len(xi))[:, None] + s
        cols = np.arange(n)[None, :]
        mask = cols > rows
        total += -0.5 * np.sum(np.log(d2[mask]))
    return float(total)


def smale_reference(n: int, include_linear_term: bool | str = True) -> float:
    """Reference minimal log energy for ``n`` points (sum over i < j).

    include_linear_term:
        ``False`` -- truncated formula of Smale (1998), used in Lee & Mortari
        (2017); its O(N) error dominates c log N for large N and makes c < 0.
        ``True`` -- adds the conjectured linear term C_LOG / 2 * N
        (Brauchart et al., 2012; Betermin & Sandier, 2018).
        ``"rsz"`` -- fitted formula f(0, N) of Rakhmanov, Saff & Zhou (1994, Eq. 4.6).
    """
    v = -0.25 * math.log(4 / math.e) * n**2 - 0.25 * n * math.log(n)
    if include_linear_term == "rsz":
        return v - 0.026422 * n + 0.13822
    if include_linear_term:
        v += 0.5 * C_LOG * n
    return v


def smale_c(
    points: np.ndarray, include_linear_term: bool | str = True, energy: float | None = None
) -> float:
    """Smale's constant c = (V - V_min) / log N, with V_min from `smale_reference`."""
    n = len(points)
    v = log_energy(points) if energy is None else energy
    return (v - smale_reference(n, include_linear_term)) / math.log(n)
