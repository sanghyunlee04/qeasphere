"""Basic spherical geometry on the unit sphere (vectorised with NumPy)."""

from __future__ import annotations

import numpy as np


def normalize(v: np.ndarray) -> np.ndarray:
    """Project vectors onto the unit sphere."""
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def arc_length(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Great-circle distance (radians) between unit vectors, numerically stable."""
    cross = np.linalg.norm(np.cross(p, q), axis=-1)
    dot = np.sum(p * q, axis=-1)
    return np.arctan2(cross, dot)


def triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Spherical excess (area on the unit sphere) of triangles ``(a, b, c)``.

    Uses the Van Oosterom & Strackee (1983) formula, which is stable for
    both small and large triangles.
    """
    triple = np.abs(np.einsum("...i,...i->...", a, np.cross(b, c)))
    den = 1.0 + np.sum(a * b, -1) + np.sum(b * c, -1) + np.sum(c * a, -1)
    return 2.0 * np.arctan2(triple, den)


def vertex_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior (dihedral) angle at vertex ``a`` of spherical triangle ``(a, b, c)``."""
    tb = b - np.sum(a * b, -1, keepdims=True) * a
    tc = c - np.sum(a * c, -1, keepdims=True) * a
    return np.arctan2(np.linalg.norm(np.cross(tb, tc), axis=-1), np.sum(tb * tc, -1))


def triangle_angles(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angles ``[A, B, C]`` of spherical triangles, shape ``(..., 3)``."""
    return np.stack(
        [vertex_angle(a, b, c), vertex_angle(b, c, a), vertex_angle(c, a, b)], axis=-1
    )


def slerp(p: np.ndarray, q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Point at fraction ``t`` of the great-circle arc from ``p`` to ``q``."""
    omega = arc_length(p, q)[..., None]
    t = np.asarray(t, dtype=float)[..., None]
    s = np.sin(omega)
    return (np.sin((1.0 - t) * omega) * p + np.sin(t * omega) * q) / s


def equal_area_split_point(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, method: str = "closed_form"
) -> np.ndarray:
    """Point ``d`` on arc ``bc`` such that ``area(a, b, d) == area(a, d, c)``.

    Parameters
    ----------
    a, b, c : (n, 3) arrays of unit vectors. ``bc`` is the side to split.
    method : ``"closed_form"`` (Lee & Mortari, 2017, Eqs. 2-8) or
        ``"bisection"`` (numerical root finding, used for verification).
    """
    if method == "closed_form":
        return _split_closed_form(a, b, c)
    if method == "bisection":
        return _split_bisection(a, b, c)
    raise ValueError(f"unknown method {method!r}")


def _split_closed_form(a, b, c):
    ang = triangle_angles(a, b, c)
    A, B, C = ang[:, 0], ang[:, 1], ang[:, 2]
    side_a = arc_length(b, c)  # side to split
    side_c = arc_length(a, b)
    # Eq. (4): x + y = D, with x the angle at a in the sub-triangle (a, b, d)
    D = 0.5 * (A + C - B + np.pi)
    num = np.cos(D) + np.cos(B)
    den = np.sin(B) * np.cos(side_c) - np.sin(D)
    x = np.mod(np.arctan2(num, den), np.pi)  # Eq. (7), branch chosen in (0, pi)
    # Side z = arc(b, d) from the four-part (cotangent) formula; equivalent to
    # Eq. (8) but free of the arcsin ambiguity.
    z = np.arctan2(
        np.sin(side_c) * np.sin(x),
        np.cos(side_c) * np.cos(B) * np.sin(x) + np.sin(B) * np.cos(x),
    )
    # Eq. (2)
    d = (c * np.sin(z)[:, None] + b * np.sin(side_a - z)[:, None]) / np.sin(side_a)[:, None]
    return normalize(d)


def _split_bisection(a, b, c, iterations: int = 64):
    half = 0.5 * triangle_area(a, b, c)
    lo = np.zeros(len(a))
    hi = np.ones(len(a))
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        too_small = triangle_area(a, b, slerp(b, c, mid)) < half
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)
    return slerp(b, c, 0.5 * (lo + hi))
