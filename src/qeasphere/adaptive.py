"""Variable-resolution meshes by equal-mass bisection (experimental).

Generalisation of quasi-equal area subdivision to a density ``rho`` on the
sphere: every triangle is split across the side chosen by the uniform
algorithm into two halves of equal *mass* ``int rho dA`` instead of equal
area. For ``rho = const`` the method reduces to the uniform algorithm.

Conformity. The split side of every triangle is taken from a reference copy
of the mesh built with ``rho = const`` (same connectivity), so that the two
triangles sharing a side always split the same side, as in the uniform
algorithm. Only the positions of the split points depend on ``rho``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .geometry import equal_area_split_point, normalize, slerp, triangle_angles, triangle_area
from .subdivision import _edge_keys, _initial_split, reshape_obtuse

Density = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------- quadrature
def _sub_barycentric(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric centroids and corner weights of the 4**k sub-triangles of a triangle."""
    tris = [np.eye(3)]
    for _ in range(k):
        new = []
        for t in tris:
            a, b, c = t
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            new += [np.array(x) for x in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])]
        tris = new
    tris = np.array(tris)  # (m, 3 corners, 3 barycentric)
    return tris, tris.mean(axis=1)


_TRIS, _CENTRES = _sub_barycentric(2)  # 16 sub-triangles


def triangle_mass(a: np.ndarray, b: np.ndarray, c: np.ndarray, rho: Density) -> np.ndarray:
    """Approximate int rho dA over spherical triangles (a, b, c): 16-point midpoint rule.

    Each sub-triangle is the spherical triangle spanned by the normalised
    images of its planar corners; its area is exact and rho is sampled at the
    normalised centroid. The sub-areas sum exactly to the triangle area.
    """
    n = len(a)
    corners = np.stack([a, b, c], axis=1)  # (n, 3, 3)
    p = normalize(np.einsum("mkj,njd->nmkd", _TRIS, corners))  # (n, m, 3, 3)
    area = triangle_area(p[:, :, 0].reshape(-1, 3), p[:, :, 1].reshape(-1, 3),
                         p[:, :, 2].reshape(-1, 3)).reshape(n, -1)
    q = normalize(np.einsum("mj,njd->nmd", _CENTRES, corners)).reshape(-1, 3)
    return np.sum(area * rho(q).reshape(n, -1), axis=1)


def equal_mass_split_point(a, b, c, rho: Density, iterations: int = 40) -> np.ndarray:
    """Point d on arc bc with mass(a, b, d) == mass(a, d, c) (bisection on the arc parameter)."""
    lo = np.zeros(len(a))
    hi = np.ones(len(a))
    for _ in range(iterations):
        t = 0.5 * (lo + hi)
        d = slerp(b, c, t)
        f = triangle_mass(a, b, d, rho) - triangle_mass(a, d, c, rho)
        lo = np.where(f < 0, t, lo)
        hi = np.where(f < 0, hi, t)
    return slerp(b, c, 0.5 * (lo + hi))


# ---------------------------------------------------------------- refinement
def _bisect_pair(ref, ver, faces, rho):
    """One bisection step of the reference (uniform) and the adapted mesh."""
    nv = len(ref)
    ang = triangle_angles(*(ref[faces[:, k]] for k in range(3)))
    apex = np.argmax(ang, axis=1)
    rows = np.arange(len(faces))
    fa, fb, fc = faces[rows, apex], faces[rows, (apex + 1) % 3], faces[rows, (apex + 2) % 3]
    keys = _edge_keys(fb, fc, nv)
    uniq, first, inverse, counts = np.unique(keys, return_index=True, return_inverse=True,
                                             return_counts=True)
    if np.any(counts != 2):
        raise RuntimeError("non-conforming split in the reference mesh")

    def merged(pts):
        acc = np.zeros((len(uniq), 3))
        np.add.at(acc, inverse, pts)
        return normalize(acc)

    ref_new = merged(equal_area_split_point(ref[fa], ref[fb], ref[fc]))
    ver_new = merged(equal_mass_split_point(ver[fa], ver[fb], ver[fc], rho))
    d = nv + inverse
    new_faces = np.concatenate([np.stack([fa, fb, d], 1), np.stack([fa, d, fc], 1)])
    return np.vstack([ref, ref_new]), np.vstack([ver, ver_new]), new_faces


def adaptive_subdivide(seed: str, bisections: int, rho: Density, reshape: bool = True):
    """Variable-resolution mesh: level-1 split of ``seed`` then equal-mass bisections.

    Level 1 is split as in the uniform algorithm (congruent triangles around
    each face centre); the density acts from the first bisection on.
    Returns (vertices, faces).
    """
    ref, faces = _initial_split(seed)
    ver = ref.copy()
    for _ in range(bisections):
        ref, ver, faces = _bisect_pair(ref, ver, faces, rho)
    if reshape:
        faces, _ = reshape_obtuse(ver, faces)
    return ver, faces


def tanh_density(centre_lonlat=(127.5, 36.5), radius_deg=15.0, width_deg=5.0, ratio=4.0) -> Density:
    """Density for a circular high-resolution region (MPAS-style tanh transition).

    The target spacing is ``ratio`` times finer inside the region, so the
    density (cells per area) is ``ratio**2`` times higher there.
    """
    lon, lat = np.radians(centre_lonlat)
    c = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    r0, w, g = np.radians(radius_deg), np.radians(width_deg), 1.0 / ratio**2

    def rho(x):
        d = np.arccos(np.clip(x @ c, -1, 1))
        return (1 - g) / 2 * (np.tanh((r0 - d) / w) + 1) + g

    return rho


# ---------------------------------------------------------------- local refinement
def _longest_local(ref_tri):
    """Index k (0..2) of the vertex opposite the longest side, from reference coordinates."""
    ang = triangle_angles(ref_tri[:, 0], ref_tri[:, 1], ref_tri[:, 2])
    return np.argmax(ang, axis=1)


def adaptive_refine(seed: str, rho: Density, n_target: int, reshape: bool = True,
                    max_passes: int = 200, return_info: bool = False, split: str = "area",
                    tol: float = 0.05):
    """Variable-resolution mesh by local, conforming equal-mass bisection.

    Leaf triangles whose mass exceeds ``M = total mass / (2 * (n_target - 2))``
    (the mass per triangle of a uniform mesh with about ``n_target`` vertices)
    are bisected. A triangle is always split together with its neighbour
    across the split side (a *diamond*); if that neighbour is coarser, the
    neighbour is refined first (conforming closure, as in newest-vertex or
    longest-edge bisection). The split side of every triangle is the longest
    side in the reference geometry of the uniform algorithm, so all meshes
    produced are conforming subsets of the uniform hierarchy.

    A triangle is refined only if its mass exceeds ``(1 + tol) * M``, so that the
    small area differences of the uniform hierarchy (below 1 %) do not trigger
    partial refinement; with constant density the result is a uniform level.

    Returns (vertices, faces) or, with ``return_info``, also a dict.
    """
    ref, faces = _initial_split(seed)
    ver = ref.copy()
    ref_list, ver_list = [ref], [ver]
    nvert = len(ref)
    faces = [tuple(f) for f in faces]
    total = float(np.sum(triangle_mass(*(ver[np.array(faces)[:, k]] for k in range(3)), rho)))
    m_max = (1.0 + tol) * total / (2.0 * (n_target - 2))
    passes = forced_total = 0

    def coords(store, idx):
        return np.vstack(store)[idx]

    while passes < max_passes:
        passes += 1
        R = np.vstack(ref_list)
        V = np.vstack(ver_list)
        F = np.array(faces)
        mass = triangle_mass(V[F[:, 0]], V[F[:, 1]], V[F[:, 2]], rho)
        apex = _longest_local(R[F])
        rows = np.arange(len(F))
        ea, eb = F[rows, (apex + 1) % 3], F[rows, (apex + 2) % 3]
        keys = np.minimum(ea, eb).astype(np.int64) * (1 << 32) + np.maximum(ea, eb)
        # neighbour across each edge
        edge_faces: dict[int, list[int]] = {}
        for i, f in enumerate(faces):
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edge_faces.setdefault(min(a, b) * (1 << 32) + max(a, b), []).append(i)
        want = set(np.flatnonzero(mass > m_max).tolist())
        if not want:
            break
        diamonds, forced, queue = {}, set(), list(want)
        while queue:
            t = queue.pop()
            k = int(keys[t])
            if k in diamonds:
                continue
            nb = [x for x in edge_faces[k] if x != t]
            if not nb:
                raise RuntimeError("open mesh")
            n = nb[0]
            if int(keys[n]) == k:
                diamonds[k] = (t, n)
            elif n not in forced:
                forced.add(n)  # coarser neighbour: refine it first (closure)
                queue.append(n)
        forced_total += len(forced)
        if not diamonds:
            raise RuntimeError("no compatible diamond found; refinement edges inconsistent")
        dk = np.array(list(diamonds.keys()))
        pairs = np.array(list(diamonds.values()))
        tri = pairs.reshape(-1)
        fa, fb, fc = F[tri, apex[tri]], ea[tri], eb[tri]
        if split == "midpoint":
            # ablation: plain geodesic midpoint bisection instead of the
            # equal-area bisection of Lee and Mortari (2017)
            ref_pts = slerp(R[fb], R[fc], 0.5)
            ver_pts = slerp(V[fb], V[fc], 0.5)
        else:
            ref_pts = equal_area_split_point(R[fa], R[fb], R[fc])
            if split == "mass":
                ver_pts = equal_mass_split_point(V[fa], V[fb], V[fc], rho)
            else:
                ver_pts = equal_area_split_point(V[fa], V[fb], V[fc])
        ref_new = normalize(ref_pts[0::2] + ref_pts[1::2])
        ver_new = normalize(ver_pts[0::2] + ver_pts[1::2])
        new_idx = nvert + np.arange(len(dk))
        nvert += len(dk)
        ref_list.append(ref_new)
        ver_list.append(ver_new)
        d_of = np.repeat(new_idx, 2)
        done = set(tri.tolist())
        new_faces = [f for i, f in enumerate(faces) if i not in done]
        for a, b, c, d in zip(fa, fb, fc, d_of):
            new_faces.append((int(a), int(b), int(d)))
            new_faces.append((int(a), int(d), int(c)))
        faces = new_faces
    V = np.vstack(ver_list)
    F = np.array(faces, dtype=np.int64)
    if reshape:
        F, _ = reshape_obtuse(V, F)
    if return_info:
        return V, F, {"passes": passes, "forced": forced_total, "m_max": m_max}
    return V, F
