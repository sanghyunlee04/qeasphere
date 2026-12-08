"""Quasi-equal area subdivision of a Platonic sphere.

Level 0 is the spherical Platonic solid. Level 1 splits every p-gonal face
into p equal-area triangles around its centre (trisection for triangular
faces). Every further level splits each triangle into two equal-area
triangles across its longest side (Lee & Mortari, 2017).

Adjacent triangles split their shared longest side at the same point, so the
new vertex is created once per edge. The implementation keys new vertices by
edge, which makes each level O(F log F) instead of the O(F * N) nearest-point
search of the original MATLAB code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import equal_area_split_point, normalize, triangle_angles
from .polyhedra import platonic_solid


@dataclass
class Mesh:
    """Triangulated sphere: unit-vector vertices and CCW triangle indices."""

    vertices: np.ndarray
    faces: np.ndarray
    level: int
    solid: str
    info: dict = field(default_factory=dict)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def face_centers(self) -> np.ndarray:
        """Normalised centroids of the triangles (alternative point set)."""
        return normalize(self.vertices[self.faces].sum(axis=1))


def _edge_keys(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    return lo.astype(np.int64) * n + hi


def _initial_split(name: str, rotation=None) -> tuple[np.ndarray, np.ndarray]:
    """Level 1: split each p-gonal face into p triangles around its centre."""
    verts, faces = platonic_solid(name, rotation)
    new_verts = [verts]
    tris = []
    nv = len(verts)
    for k, face in enumerate(faces):
        centre = normalize(verts[face].mean(axis=0))
        new_verts.append(centre[None])
        cidx = nv + k
        for a, b in zip(face, np.roll(face, -1)):
            tris.append((a, b, cidx))
    return np.vstack(new_verts), np.array(tris, dtype=np.int64)


def bisect(
    vertices: np.ndarray,
    faces: np.ndarray,
    method: str = "closed_form",
    merge: str = "mean",
):
    """Split every triangle in two equal-area triangles across its longest side.

    The two triangles sharing a split edge each define an equal-area point.
    They coincide exactly only while the pair is mirror-symmetric (up to
    level 4-5); afterwards they differ slightly and must be merged:
    ``merge="first"`` keeps the point of the first triangle (behaviour of the
    original MATLAB code, which merged points closer than a tolerance) and
    ``merge="mean"`` uses their normalised mean.

    Returns new ``(vertices, faces, info)``. ``info['max_split_mismatch']`` is
    the largest distance (radians, chord) between the two candidate points of
    an edge, and ``info['nonconforming_edges']`` counts edges split by only
    one triangle (0 means no hanging vertices).
    """
    nv = len(vertices)
    A, B, C = (vertices[faces[:, k]] for k in range(3))
    ang = triangle_angles(A, B, C)
    apex = np.argmax(ang, axis=1)  # largest angle is opposite the longest side
    # Rotate each face so that its apex is first: (a, b, c), split side bc.
    rows = np.arange(len(faces))
    fa = faces[rows, apex]
    fb = faces[rows, (apex + 1) % 3]
    fc = faces[rows, (apex + 2) % 3]

    keys = _edge_keys(fb, fc, nv)
    uniq, first, inverse, counts = np.unique(
        keys, return_index=True, return_inverse=True, return_counts=True
    )
    pts = equal_area_split_point(vertices[fa], vertices[fb], vertices[fc], method)
    mismatch = float(np.max(np.linalg.norm(pts - pts[first][inverse], axis=1)))
    if merge == "first":
        new_pts = pts[first]
    elif merge == "mean":
        acc = np.zeros((len(uniq), 3))
        np.add.at(acc, inverse, pts)
        new_pts = normalize(acc)
    else:
        raise ValueError(f"unknown merge {merge!r}")

    d = nv + inverse
    new_faces = np.concatenate([np.stack([fa, fb, d], 1), np.stack([fa, d, fc], 1)])
    info = {
        "max_split_mismatch": mismatch,
        "nonconforming_edges": int(np.sum(counts != 2)),
    }
    return np.vstack([vertices, new_pts]), new_faces, info


def reshape_obtuse(
    vertices: np.ndarray, faces: np.ndarray, threshold_deg: float = 99.0
):
    """Flip the shared longest edge of pairs of obtuse triangles.

    Step 2 of the quasi-equal area algorithm. Vertices are unchanged; only
    the connectivity changes, so triangle areas are no longer exactly equal.
    The default threshold (90 deg x 1.1) follows the original implementation.
    """
    nv = len(vertices)
    A, B, C = (vertices[faces[:, k]] for k in range(3))
    ang = triangle_angles(A, B, C)
    apex = np.argmax(ang, axis=1)
    obtuse = ang[np.arange(len(faces)), apex] > np.deg2rad(threshold_deg)
    idx = np.flatnonzero(obtuse)
    if idx.size == 0:
        return faces.copy(), 0
    a = faces[idx, apex[idx]]
    b = faces[idx, (apex[idx] + 1) % 3]
    c = faces[idx, (apex[idx] + 2) % 3]
    keys = _edge_keys(b, c, nv)
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    pair = np.flatnonzero(ks[:-1] == ks[1:])  # positions of the first of each pair
    i1, i2 = order[pair], order[pair + 1]
    # Face 1 = (a1, b, c), face 2 = (a2, c, b). Quad a1-b-a2-c; flip to a1-a2.
    a1, b1, c1, a2 = a[i1], b[i1], c[i1], a[i2]
    out = faces.copy()
    out[idx[i1]] = np.stack([a1, b1, a2], 1)
    out[idx[i2]] = np.stack([a1, a2, c1], 1)
    return out, int(len(pair))


def subdivide(
    solid: str = "icosahedron",
    level: int = 5,
    reshape: bool = False,
    method: str = "closed_form",
    rotation: np.ndarray | None = None,
    merge: str = "mean",
) -> Mesh:
    """Build the quasi-equal area mesh of ``solid`` at ``level``.

    Parameters
    ----------
    solid : one of ``tetrahedron, cube, octahedron, dodecahedron, icosahedron``.
    level : 0 = Platonic sphere, 1 = initial p-section, n = n-1 bisections.
    reshape : apply the final obtuse-to-acute reshaping (Step 2).
    method : split-point solver, ``"closed_form"`` or ``"bisection"``.
    rotation : optional 3x3 rotation applied to the initial solid.
    merge : how to merge the two split points of a shared edge, see `bisect`.
    """
    if level < 0:
        raise ValueError("level must be >= 0")
    if level == 0:
        verts, faces = platonic_solid(solid, rotation)
        if any(len(f) != 3 for f in faces):
            raise ValueError("level 0 of a non-triangular solid is not a triangle mesh")
        return Mesh(verts, np.array(faces, dtype=np.int64), 0, solid)
    verts, faces = _initial_split(solid, rotation)
    info = {"max_split_mismatch": 0.0, "nonconforming_edges": 0, "flipped_pairs": 0}
    for _ in range(level - 1):
        verts, faces, step = bisect(verts, faces, method, merge)
        info["max_split_mismatch"] = max(info["max_split_mismatch"], step["max_split_mismatch"])
        info["nonconforming_edges"] += step["nonconforming_edges"]
    if reshape:
        faces, info["flipped_pairs"] = reshape_obtuse(verts, faces)
    return Mesh(verts, faces, level, solid, info)


def expected_counts(solid: str, level: int) -> tuple[int, int]:
    """Closed-form number of vertices and faces at ``level``.

    For level n >= 1: f_n = f * p * 2**(n-1) and, by Euler's formula for a
    closed triangulation, v_n = 2 + f_n / 2.
    """
    verts, faces = platonic_solid(solid)
    f, p = len(faces), len(faces[0])
    if level == 0:
        return len(verts), f
    fn = f * p * 2 ** (level - 1)
    return 2 + fn // 2, fn
