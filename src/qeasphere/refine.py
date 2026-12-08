"""Additional refinement operators for quasi-equal area meshes (experimental).

Operators act on a closed spherical triangulation (vertices, faces):

* ``B`` -- equal-area bisection of every triangle across its longest side
  (factor 2 in triangles), see :func:`qeasphere.subdivision.bisect`;
* ``S`` -- sqrt(3) refinement: insert one point per triangle, splitting it
  into three triangles of equal area, then flip every original edge
  (factor 3 in triangles); the inserted point is the "equal-area centre";
* ``R`` -- flip the shared longest edge of obtuse triangle pairs.

A refinement *sequence* is a seed solid followed by a string of operators,
for example ``("icosahedron", "BBSBB")``. The initial p-section (level 1) is
always applied first.
"""

from __future__ import annotations

import numpy as np

from .geometry import normalize, triangle_area
from .subdivision import _edge_keys, _initial_split, bisect, reshape_obtuse


def equal_area_centre(a: np.ndarray, b: np.ndarray, c: np.ndarray, iterations: int = 20) -> np.ndarray:
    """Point p in each triangle with area(p,b,c) = area(a,p,c) = area(a,b,p).

    Newton iteration on barycentric weights (u, v, 1-u-v) of the
    normalised point u*a + v*b + w*c, with a finite-difference Jacobian.
    """
    target = triangle_area(a, b, c)[:, None] / 3.0
    uv = np.full((len(a), 2), 1.0 / 3.0)

    def residual(uv_):
        w = 1.0 - uv_[:, 0:1] - uv_[:, 1:2]
        p = normalize(uv_[:, 0:1] * a + uv_[:, 1:2] * b + w * c)
        s = np.stack([triangle_area(p, b, c), triangle_area(a, p, c)], axis=1)
        return s - target, p

    h = 1e-7
    for _ in range(iterations):
        r, p = residual(uv)
        active = np.max(np.abs(r), axis=1) > 1e-15 * np.maximum(target[:, 0], 1e-300)
        if not active.any():
            break
        J = np.empty((len(a), 2, 2))
        for k in range(2):
            d = np.zeros(2)
            d[k] = h
            J[:, :, k] = (residual(uv + d)[0] - r) / h
        J[~active] = np.eye(2)
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        J[np.abs(det) < 1e-300] = np.eye(2)
        step = np.linalg.solve(J, r[:, :, None])[:, :, 0]
        step[~active] = 0.0
        uv = uv - np.clip(step, -0.2, 0.2)
    return residual(uv)[1]


def sqrt3(vertices: np.ndarray, faces: np.ndarray, centre: str = "equal_area"):
    """sqrt(3) refinement: one new point per triangle, then flip all old edges."""
    nv, nf = len(vertices), len(faces)
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    if centre == "equal_area":
        p = equal_area_centre(a, b, c)
    elif centre == "centroid":
        p = normalize(a + b + c)
    else:
        raise ValueError(f"unknown centre {centre!r}")
    new_index = nv + np.arange(nf)
    # every face contributes its three directed edges (i -> j)
    i = faces.reshape(-1)
    j = np.roll(faces, -1, axis=1).reshape(-1)
    owner = np.repeat(np.arange(nf), 3)
    keys = _edge_keys(i, j, nv)
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    if not np.all(ks[0::2] == ks[1::2]):
        raise ValueError("mesh is not a closed manifold triangulation")
    first, second = order[0::2], order[1::2]
    # directed edge i->j belongs to face 'first'; the twin j->i to face 'second'
    ci, cj = new_index[owner[first]], new_index[owner[second]]
    e0, e1 = i[first], j[first]
    # face 'first' is CCW with edge e0->e1; new triangles keep CCW orientation
    f1 = np.stack([ci, e0, cj], axis=1)
    f2 = np.stack([ci, cj, e1], axis=1)
    return np.vstack([vertices, p]), np.concatenate([f1, f2])


def refine(seed: str, ops: str, centre: str = "equal_area", merge: str = "mean"):
    """Build a mesh from a seed solid and an operator string over {'B','S','R'}.

    Obtuse pairs are reshaped automatically before every 'S' and at the end.
    Returns (vertices, faces).
    """
    v, f = _initial_split(seed)
    for op in ops:
        if op == "B":
            v, f, _ = bisect(v, f, merge=merge)
        elif op == "S":
            f, _ = reshape_obtuse(v, f)
            v, f = sqrt3(v, f, centre)
        elif op == "R":
            f, _ = reshape_obtuse(v, f)
        else:
            raise ValueError(f"unknown operator {op!r}")
    f, _ = reshape_obtuse(v, f)
    return v, f


def count(seed_faces_times_p: int, ops: str) -> tuple[int, int]:
    """Vertex and face counts for an operator string, given f*p after level 1."""
    nf = seed_faces_times_p
    for op in ops:
        nf *= {"B": 2, "S": 3, "R": 1}[op]
    return 2 + nf // 2, nf
