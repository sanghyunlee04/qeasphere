"""The five Platonic solids, projected onto the unit sphere."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

from .geometry import normalize

PHI = (1.0 + 5.0**0.5) / 2.0

SOLIDS = ("tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron")


def _raw_vertices(name: str) -> np.ndarray:
    if name == "tetrahedron":
        return np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    if name == "cube":
        return np.array(list(product((-1, 1), repeat=3)), float)
    if name == "octahedron":
        return np.vstack([np.eye(3), -np.eye(3)])
    if name == "icosahedron":
        v = []
        for s1, s2 in product((-1, 1), repeat=2):
            v += [[0, s1, s2 * PHI], [s1, s2 * PHI, 0], [s2 * PHI, 0, s1]]
        return np.array(v, float)
    if name == "dodecahedron":
        v = [list(p) for p in product((-1, 1), repeat=3)]
        for s1, s2 in product((-1, 1), repeat=2):
            v += [[0, s1 / PHI, s2 * PHI], [s1 / PHI, s2 * PHI, 0], [s2 * PHI, 0, s1 / PHI]]
        return np.array(v, float)
    raise ValueError(f"unknown solid {name!r}; choose one of {SOLIDS}")


def platonic_solid(name: str, rotation: np.ndarray | None = None):
    """Vertices (unit vectors) and polygonal faces of a Platonic solid.

    Returns
    -------
    vertices : (v, 3) float array
    faces : list of index arrays, each listing one face's vertices
        counter-clockwise when seen from outside the sphere.
    """
    verts = normalize(_raw_vertices(name))
    if rotation is not None:
        verts = verts @ np.asarray(rotation, float).T
    hull = ConvexHull(verts)
    # Group hull triangles that lie in the same plane into polygonal faces.
    keys = np.round(hull.equations, 8)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    faces = []
    for g in range(group.max() + 1):
        idx = np.unique(hull.simplices[group.ravel() == g])
        normal = hull.equations[group.ravel() == g][0, :3]
        center = verts[idx].mean(axis=0)
        # Sort the face's vertices counter-clockwise around its outward normal.
        e1 = normalize(verts[idx[0]] - center)
        e2 = np.cross(normal, e1)
        rel = verts[idx] - center
        order = np.argsort(np.arctan2(rel @ e2, rel @ e1))
        faces.append(idx[order])
    return verts, faces
