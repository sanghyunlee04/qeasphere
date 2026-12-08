"""Hierarchical cell index for the quasi-equal area bisection hierarchy (DGGS).

The icosahedral quasi-equal area subdivision of Lee and Mortari (2017) is a
newest-vertex bisection: every triangle is split across the side opposite its
newest vertex (the largest angle is always at the newest vertex: verified with
the exact geometry to level 16 and, by planar continuation, below it; see
examples/nvb_margin.py). The hierarchy is therefore a forest of 60 binary
trees, one per level-1 triangle, and every cell has exactly one parent and two
children (aperture 2).

Cells and vertex order
    A cell is a spherical triangle (v0, v1, v2), counter-clockwise seen from
    outside, with v0 its newest vertex. Its base is the side v1 v2, split at
    the point d; the children are
        child 0 = (d, v0, v1),    child 1 = (d, v2, v0).
    Edge e_i is the side opposite v_i, so e_0 is the base.

Cell identifiers (64-bit, S2-like)
    id = ((root << k | path) << 1 | 1) << (MAX_LEVEL - k)
    root: 0..59 (6 bits); path: k child digits, most significant first;
    a trailing sentinel bit marks the level k (number of bisections after
    level 1). MAX_LEVEL = 57 bisections (cells of about 1 cm on the Earth).
    Sorting identifiers keeps the descendants of a cell contiguous (a range
    query per cell); with the present child order only half of consecutive
    cells share an edge (a continuous Sierpinski curve would need a
    level-dependent child order; to do).

Geometry
    Down to EXACT_LEVEL (default 12 bisections, cells of about 75 km) the
    split point of a base is the normalised mean of the equal-area split
    points computed from the cell and from its base neighbour, as in
    ``subdivision.bisect(merge="mean")``, so the cells are identical (to
    rounding) to the uniform meshes of the paper; these levels are built once,
    vectorised, and stored as tables (about 245,000 cells at level 12).
    Below EXACT_LEVEL the base is split at its great-circle midpoint, which
    depends only on the two end points and therefore needs no neighbour.
    For such small triangles the equal-area point and the midpoint differ by
    less than 6e-7 of the edge length, and the area imbalance of a midpoint
    split is below 2.3e-6 (decreasing by a factor of 4 every two levels), so
    the cells remain equal in area to within the 0.2 % of the exact levels.
    ``_verts_exact`` keeps the exact rule at any level for verification.
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np

from .geometry import equal_area_split_point, normalize
from .subdivision import _initial_split

MAX_LEVEL = 57
N_ROOTS = 60
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))


# ---------------------------------------------------------------- roots
def _build_roots():
    v, f = _initial_split("icosahedron")
    # _initial_split gives (a, b, centre), CCW; the centre is the newest vertex.
    tri = np.stack([f[:, 2], f[:, 0], f[:, 1]], axis=1)
    edge_owner = {}
    for r, t in enumerate(tri):
        for e in range(3):
            a, b = t[(e + 1) % 3], t[(e + 2) % 3]
            edge_owner[(a, b)] = (r, e)
    adj = np.zeros((N_ROOTS, 3, 2), dtype=np.int64)
    for r, t in enumerate(tri):
        for e in range(3):
            a, b = t[(e + 1) % 3], t[(e + 2) % 3]
            adj[r, e] = edge_owner[(b, a)]  # the neighbour traverses the edge reversed
    return v, tri, adj


_ROOT_VERTS, _ROOT_TRI, _ROOT_ADJ = _build_roots()


# ---------------------------------------------------------------- id arithmetic
def make_id(root: int, digits=()) -> int:
    """Identifier of the cell reached from ``root`` by the child ``digits`` (0/1)."""
    if not 0 <= root < N_ROOTS:
        raise ValueError("root must be in 0..59")
    k = len(digits)
    if k > MAX_LEVEL:
        raise ValueError(f"level above {MAX_LEVEL}")
    path = 0
    for d in digits:
        path = (path << 1) | int(d)
    return (((root << k) | path) << 1 | 1) << (MAX_LEVEL - k)


def _lsb(cid: int) -> int:
    return cid & -cid


def level(cid: int) -> int:
    """Number of bisections after level 1 (0 for the 60 root triangles)."""
    return MAX_LEVEL - (_lsb(cid).bit_length() - 1)


def root(cid: int) -> int:
    return cid >> (MAX_LEVEL + 1)


def digits(cid: int) -> tuple[int, ...]:
    k = level(cid)
    path = (cid >> (MAX_LEVEL - k + 1)) & ((1 << k) - 1)
    return tuple((path >> (k - 1 - i)) & 1 for i in range(k))


def parent(cid: int) -> int:
    if level(cid) == 0:
        raise ValueError("root cell has no parent")
    new = _lsb(cid) << 1
    return (cid & -new) | new


def children(cid: int) -> tuple[int, int]:
    if level(cid) == MAX_LEVEL:
        raise ValueError("maximum level reached")
    half = _lsb(cid) >> 1
    return cid - half, cid + half


def child_index(cid: int) -> int:
    """0 or 1: which child of its parent the cell is."""
    return (cid >> (MAX_LEVEL - level(cid) + 1)) & 1


def to_token(cid: int) -> str:
    """Compact hexadecimal string, trailing zeros removed (as S2 tokens)."""
    return f"{cid:016x}".rstrip("0") or "0"


def from_token(token: str) -> int:
    return int(token.ljust(16, "0"), 16)


# ---------------------------------------------------------------- neighbours
@lru_cache(maxsize=None)
def neighbor(cid: int, edge: int) -> tuple[int, int]:
    """Same-level cell across edge ``edge`` (0, 1, 2) and the index of that
    edge in the neighbour. The mesh of every level is conforming."""
    k = level(cid)
    if k == 0:
        r, e = _ROOT_ADJ[root(cid), edge]
        return make_id(int(r)), int(e)
    p = parent(cid)
    c = child_index(cid)
    c0, c1 = children(p)
    if c == 0:  # (d, v0, v1): e0 = parent e2, e1 = half of parent base, e2 = sibling
        if edge == 2:
            return c1, 1
        if edge == 1:
            b, eb = neighbor(p, 0)
            _check(eb == 0)
            return children(b)[1], 2
        n, en = neighbor(p, 2)
    else:  # (d, v2, v0): e0 = parent e1, e1 = sibling, e2 = half of parent base
        if edge == 1:
            return c0, 2
        if edge == 2:
            b, eb = neighbor(p, 0)
            _check(eb == 0)
            return children(b)[0], 1
        n, en = neighbor(p, 1)
    # the shared side is a leg of the neighbour and the base of one of its children
    _check(en in (1, 2))
    return (children(n)[1] if en == 1 else children(n)[0]), 0


def _check(cond):
    if not cond:
        raise RuntimeError("non-conforming hierarchy (should not happen)")


def neighbors(cid: int) -> tuple[int, int, int]:
    """The three edge neighbours (across e0, e1, e2)."""
    return tuple(neighbor(cid, e)[0] for e in range(3))


# ---------------------------------------------------------------- exact geometry tables
EXACT_LEVEL = 12
_TABLES: dict = {}


def _tables(L0: int = None):
    """Vertex pool V and per-level cell tables F[k] (cells in identifier order)."""
    L0 = EXACT_LEVEL if L0 is None else L0
    if _TABLES.get("L0") == L0:
        return _TABLES["V"], _TABLES["F"]
    V = [_ROOT_VERTS]
    nv = len(_ROOT_VERTS)
    Vall = _ROOT_VERTS
    F = [_ROOT_TRI.astype(np.int64)]
    for _ in range(L0):
        f = F[-1]
        a, b, c = Vall[f[:, 0]], Vall[f[:, 1]], Vall[f[:, 2]]
        lo, hi = np.minimum(f[:, 1], f[:, 2]), np.maximum(f[:, 1], f[:, 2])
        keys = lo * (1 << 32) + hi
        uniq, inv = np.unique(keys, return_inverse=True)
        p = equal_area_split_point(a, b, c)
        acc = np.zeros((len(uniq), 3))
        np.add.at(acc, inv, p)
        d = normalize(acc)
        di = nv + inv
        nv += len(uniq)
        Vall = np.vstack([Vall, d])
        g = np.empty((2 * len(f), 3), dtype=np.int64)
        g[0::2] = np.stack([di, f[:, 0], f[:, 1]], axis=1)   # child 0 = (d, v0, v1)
        g[1::2] = np.stack([di, f[:, 2], f[:, 0]], axis=1)   # child 1 = (d, v2, v0)
        F.append(g)
    _TABLES.update(L0=L0, V=Vall, F=F)
    return Vall, F


def set_exact_level(L0: int):
    """Change EXACT_LEVEL (rebuilds the tables on next use)."""
    global EXACT_LEVEL
    EXACT_LEVEL = int(L0)
    _TABLES.clear()


def _index(cid: int) -> int:
    """Position of the cell among the cells of its level (root-major)."""
    return cid >> (MAX_LEVEL - level(cid) + 1)


def vertices(cid: int) -> np.ndarray:
    """(3, 3) array of the cell's vertices (v0 = newest vertex), CCW."""
    V, F = _tables()
    L0 = len(F) - 1
    k = level(cid)
    if k <= L0:
        return V[F[k][_index(cid)]].copy()
    anc = cid
    for _ in range(k - L0):
        anc = parent(anc)
    v0, v1, v2 = V[F[L0][_index(anc)]]
    for dgt in digits(cid)[L0:]:
        d = v1 + v2
        d /= np.linalg.norm(d)
        v0, v1, v2 = (d, v0, v1) if dgt == 0 else (d, v2, v0)
    return np.array([v0, v1, v2])


def vertices_many(ids) -> np.ndarray:
    """(n, 3, 3) vertices for an array of identifiers of one level."""
    ids = np.asarray(ids, dtype=np.uint64)
    if len(ids) == 0:
        return np.zeros((0, 3, 3))
    k = level(int(ids[0]))
    V, F = _tables()
    L0 = len(F) - 1
    idx = (ids >> np.uint64(MAX_LEVEL - k + 1)).astype(np.int64)
    if k <= L0:
        return V[F[k][idx]]
    top = idx >> (k - L0)
    tri = V[F[L0][top]]
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    for j in range(k - L0 - 1, -1, -1):
        bit = ((idx >> j) & 1).astype(bool)[:, None]
        d = normalize(v1 + v2)
        v0, v1, v2 = d, np.where(bit, v2, v0), np.where(bit, v0, v1)
    return np.stack([v0, v1, v2], axis=1)


def center(cid: int) -> np.ndarray:
    return normalize(vertices(cid).sum(axis=0)[None])[0]


# exact rule at any level (reference implementation, slow)
@lru_cache(maxsize=None)
def _verts_exact(cid: int) -> tuple:
    if level(cid) == 0:
        return tuple(map(tuple, _ROOT_VERTS[_ROOT_TRI[root(cid)]]))
    p = parent(cid)
    v0, v1, v2 = (np.array(x) for x in _verts_exact(p))
    d = np.array(_split_exact(p))
    return tuple(map(tuple, (d, v0, v1) if child_index(cid) == 0 else (d, v2, v0)))


@lru_cache(maxsize=None)
def _split_exact(cid: int) -> tuple:
    v = [np.array(x)[None] for x in _verts_exact(cid)]
    b, _ = neighbor(cid, 0)
    w = [np.array(x)[None] for x in _verts_exact(b)]
    p1, p2 = equal_area_split_point(*v)[0], equal_area_split_point(*w)[0]
    return tuple(normalize((p1 + p2)[None])[0])


def clear_cache():
    for f in (neighbor, _verts_exact, _split_exact, split_vertex_id, cell_vertex_ids):
        f.cache_clear()


# ---------------------------------------------------------------- point location
def _inside(p, tri, tol=1e-15):
    a, b, c = tri
    return (np.dot(np.cross(a, b), p) >= -tol and np.dot(np.cross(b, c), p) >= -tol
            and np.dot(np.cross(c, a), p) >= -tol)


def cells_from_points(P, lev: int) -> np.ndarray:
    """Identifiers (uint64) of the level-``lev`` cells containing the unit
    vectors ``P`` (n, 3); vectorised over the points."""
    P = normalize(np.atleast_2d(np.asarray(P, float)))
    V, F = _tables()
    L0 = len(F) - 1
    R = V[F[0]]  # (60, 3, 3)
    s = np.stack([np.einsum("rj,nj->nr", np.cross(R[:, i], R[:, (i + 1) % 3]), P)
                  for i in range(3)], axis=-1)
    idx = np.argmax(s.min(axis=-1), axis=1).astype(np.int64)  # most interior root
    tri = None
    for k in range(lev):
        if k < L0:
            c0 = F[k + 1][2 * idx]
            d, v0, v1 = V[c0[:, 0]], V[c0[:, 1]], V[c0[:, 2]]
        else:
            if tri is None:
                t = V[F[L0][idx]]
                tri = [t[:, 0], t[:, 1], t[:, 2]]
            a0, a1, a2 = tri
            d = normalize(a1 + a2)
            v0, v1 = a0, a1
        n = np.cross(v0, d)
        bit = (np.einsum("ij,ij->i", n, P) * np.einsum("ij,ij->i", n, v1)) < 0
        idx = 2 * idx + bit
        if k >= L0:
            b = bit[:, None]
            a0, a1, a2 = tri
            tri = [d, np.where(b, a2, a0), np.where(b, a0, a1)]
    ids = ((idx.astype(np.uint64) << np.uint64(1)) | np.uint64(1)) << np.uint64(MAX_LEVEL - lev)
    return ids


def cell_from_point(p, lev: int) -> int:
    """Identifier of the level-``lev`` cell that contains the unit vector ``p``."""
    return int(cells_from_points(np.asarray(p, float)[None], lev)[0])


def cell_from_lonlat(lon_deg: float, lat_deg: float, lev: int) -> int:
    lo, la = np.radians(lon_deg), np.radians(lat_deg)
    return cell_from_point([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], lev)


def cells_at_level(lev: int):
    """All cell identifiers of a level, in identifier order (Python ints)."""
    step = 1 << (MAX_LEVEL - lev + 1)
    for r in range(N_ROOTS):
        first = make_id(r, (0,) * lev)
        for i in range(1 << lev):
            yield first + i * step


def ids_at_level(lev: int) -> np.ndarray:
    """All cell identifiers of a level as a uint64 array (identifier order)."""
    idx = np.arange(N_ROOTS << lev, dtype=np.uint64)
    return ((idx << np.uint64(1)) | np.uint64(1)) << np.uint64(MAX_LEVEL - lev)


# ---------------------------------------------------------------- vertices and point-centred cells
# Every vertex is created once, as the split point of a diamond (a cell and its
# base neighbour), so the vertex sets of successive levels are nested.  A
# vertex is identified by the smaller identifier of the two cells of its
# diamond (cells of level <= MAX_LEVEL - 1); the 32 vertices of level 0
# (12 icosahedron vertices, 20 face centres) are numbered (i << 1) | 1, which
# no creator cell uses.  Vertex identifiers are a namespace of their own.
#
# The point-centred (dual) cell of a vertex at a level is its spherical
# Voronoi cell among the vertices of that level.  At even levels (N = 2 + 30
# 4^m) these are hexagons and 12 pentagons, with nested centres (aperture 4
# from even level to even level); at odd levels the Voronoi cells are
# irregular (30 quadrilaterals and 12 decagons), so the dual cells are meant
# for even levels.  The bisection mesh itself is not a Delaunay triangulation.

N_ROOT_VERTS = len(_ROOT_VERTS)


def _root_vertex_id(i: int) -> int:
    return (int(i) << 1) | 1


@lru_cache(maxsize=None)
def split_vertex_id(cid: int) -> int:
    """Identifier of the vertex created by splitting the base of cell ``cid``."""
    if level(cid) >= MAX_LEVEL:
        raise ValueError("cells of the maximum level are not split")
    b, _ = neighbor(cid, 0)
    return min(cid, b)


def vertex_level(vid: int) -> int:
    """First level whose cells have this vertex."""
    k = level(vid)
    return 0 if k == MAX_LEVEL else k + 1


@lru_cache(maxsize=None)
def cell_vertex_ids(cid: int) -> tuple[int, int, int]:
    """Vertex identifiers of (v0, v1, v2)."""
    if level(cid) == 0:
        return tuple(_root_vertex_id(i) for i in _ROOT_TRI[root(cid)])
    p = parent(cid)
    w0, w1, w2 = cell_vertex_ids(p)
    d = split_vertex_id(p)
    return (d, w0, w1) if child_index(cid) == 0 else (d, w2, w0)


def vertex_point(vid: int) -> np.ndarray:
    """Unit vector of a vertex."""
    if vertex_level(vid) == 0:
        return _ROOT_VERTS[vid >> 1].copy()
    return vertices(children(vid)[0])[0]  # newest vertex of the creator's child 0


def _cell_with_vertex(vid: int, lev: int) -> int:
    vl = vertex_level(vid)
    if lev < vl:
        raise ValueError(f"vertex appears at level {vl}")
    if vl == 0:
        r = int(np.nonzero((_ROOT_TRI == (vid >> 1)).any(axis=1))[0][0])
        c = make_id(r)
    else:
        c = children(vid)[0]
    while level(c) < lev:
        pos = cell_vertex_ids(c).index(vid)
        c = children(c)[0 if pos < 2 else 1]  # child 0 keeps v0, v1; child 1 keeps v2, v0
    return c


def vertex_cells(vid: int, lev: int) -> list[int]:
    """Cells of level ``lev`` around a vertex, counter-clockwise seen from outside."""
    start = c = _cell_with_vertex(vid, lev)
    ring = []
    for _ in range(64):
        ring.append(c)
        i = cell_vertex_ids(c).index(vid)
        c, _ = neighbor(c, (i + 1) % 3)  # across the side (v_i, v_{i+2})
        if c == start:
            return ring
    raise RuntimeError("vertex ring not closed")


def vertex_neighbors(vid: int, lev: int) -> list[int]:
    """Vertices joined to ``vid`` by a mesh edge at level ``lev`` (counter-clockwise)."""
    out = []
    for c in vertex_cells(vid, lev):
        ids = cell_vertex_ids(c)
        out.append(ids[(ids.index(vid) + 1) % 3])
    return out


def vertex_ids_at_level(lev: int) -> list[int]:
    """All vertex identifiers of a level (level-0 vertices first, then by creation)."""
    out = [_root_vertex_id(i) for i in range(N_ROOT_VERTS)]
    for k in range(lev):
        for c in cells_at_level(k):
            if split_vertex_id(c) == c:
                out.append(c)
    return out


def _gnomonic_basis(v):
    a = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = normalize(np.cross(a, v)[None])[0]
    return e1, np.cross(v, e1)


def dual_cell(vid: int, lev: int) -> np.ndarray:
    """Vertices (m, 3) of the spherical Voronoi cell of ``vid`` among the
    vertices of level ``lev``, counter-clockwise seen from outside."""
    ring1 = set(vertex_neighbors(vid, lev))
    cand = set(ring1)
    for w in ring1:
        cand.update(vertex_neighbors(w, lev))
    cand.discard(vid)
    v = vertex_point(vid)
    W = np.array([vertex_point(w) for w in cand])
    e1, e2 = _gnomonic_basis(v)
    # half-planes  x . (v - w) >= 0  for  x = v + u1 e1 + u2 e2
    A = np.stack([W @ e1, W @ e2], axis=1)
    b = 1.0 - W @ v
    R = 4.0 * np.sqrt(np.max(2.0 * b))
    poly = [np.array(p) for p in ((-R, -R), (R, -R), (R, R), (-R, R))]
    for a_, b_ in zip(A, b):
        out = []
        for j in range(len(poly)):
            p, q = poly[j], poly[(j + 1) % len(poly)]
            sp, sq = b_ - a_ @ p, b_ - a_ @ q
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                out.append(p + (q - p) * (sp / (sp - sq)))
        poly = out
    P = np.array(poly)
    keep = np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1) > 1e-12 * R
    P = P[keep]
    return normalize(v[None] + P[:, :1] * e1[None] + P[:, 1:] * e2[None])


def vertex_from_point(p, lev: int) -> int:
    """Vertex of level ``lev`` nearest to the unit vector ``p`` (the dual cell
    that contains it)."""
    p = normalize(np.asarray(p, float)[None])[0]
    c = cell_from_point(p, lev)
    cand = set()
    for w in cell_vertex_ids(c):
        cand.add(w)
        cand.update(vertex_neighbors(w, lev))
    cand = sorted(cand)
    return cand[int(np.argmax([vertex_point(w) @ p for w in cand]))]


# ---------------------------------------------------------------- variable resolution as cell sets
# A variable-resolution grid is a set of cells of mixed levels that covers the
# sphere without overlap and is conforming (no hanging vertices).  Refinement
# splits a cell together with its base neighbour (a diamond); a coarser base
# neighbour is split first (newest-vertex closure).  Every such grid is a
# subset of the hierarchy, so two grids are related cell by cell through
# ancestors and descendants (no geometric intersection is needed to transfer
# data between them).

def _leaf_ancestor(cid: int, leaves: set) -> int | None:
    c = cid
    while True:
        if c in leaves:
            return c
        if level(c) == 0:
            return None
        c = parent(c)


def split_cell(leaves: set, cid: int) -> None:
    """Split leaf ``cid`` of the conforming cell set ``leaves`` (in place),
    with the closure needed to keep the set conforming."""
    if cid not in leaves:
        return
    b, _ = neighbor(cid, 0)
    while b not in leaves:
        a = _leaf_ancestor(b, leaves)
        if a is None:
            raise RuntimeError("base neighbour already split: set is not conforming")
        split_cell(leaves, a)
        if cid not in leaves:
            return
    for c in (cid, b):
        leaves.discard(c)
        leaves.update(children(c))


def root_cells() -> set:
    return {make_id(r) for r in range(N_ROOTS)}


def _by_level(ids):
    out = {}
    for c in ids:
        out.setdefault(level(c), []).append(c)
    return out


def cell_vertices_mixed(ids) -> np.ndarray:
    """(n, 3, 3) vertices for identifiers of mixed levels (input order)."""
    ids = list(ids)
    out = np.empty((len(ids), 3, 3))
    pos = {}
    for i, c in enumerate(ids):
        pos.setdefault(level(c), []).append(i)
    for k, ii in pos.items():
        out[ii] = vertices_many(np.array([ids[i] for i in ii], dtype=np.uint64))
    return out


def adaptive_cells(rho, n_target: int, tol: float = 0.05, max_passes: int = 200) -> set:
    """Variable-resolution cell set for the density ``rho`` (cells per area):
    cells with mass ``int rho dA`` above ``(1 + tol) M``, with ``M`` the mass per
    cell of a uniform grid of about ``n_target`` vertices, are split (with
    closure) until none is left. Same rule as ``adaptive.adaptive_refine``."""
    from .adaptive import triangle_mass
    leaves = root_cells()
    ids = sorted(leaves)
    tri = cell_vertices_mixed(ids)
    total = float(triangle_mass(tri[:, 0], tri[:, 1], tri[:, 2], rho).sum())
    m_max = (1.0 + tol) * total / (2.0 * (n_target - 2))
    for _ in range(max_passes):
        ids = sorted(leaves)
        tri = cell_vertices_mixed(ids)
        mass = triangle_mass(tri[:, 0], tri[:, 1], tri[:, 2], rho)
        marked = [c for c, m in zip(ids, mass) if m > m_max]
        if not marked:
            return leaves
        for c in marked:
            split_cell(leaves, c)
    raise RuntimeError("refinement did not converge")


def is_conforming(leaves: set) -> bool:
    """True if no cell side carries a hanging vertex: across every side the
    neighbouring leaf shares the whole side."""
    for c in leaves:
        for e in range(3):
            n, en = neighbor(c, e)
            if n in leaves:
                continue
            a = _leaf_ancestor(n, leaves)
            if a is not None:
                # coarser: the side must be a whole side of a, i.e. the base of its child n
                if level(c) - level(a) != 1 or en != 0:
                    return False
                continue
            # finer: the side must be a leg of n, kept whole by the child that has it as base
            if en == 0 or (children(n)[1] if en == 1 else children(n)[0]) not in leaves:
                return False
    return True


def transfer_map(old: set, new: set) -> dict:
    """For every new cell: ('same', c), ('child_of', ancestor in old) or
    ('parent_of', [old descendants]). Exact, from the identifiers alone."""
    out = {}
    old_sorted = np.array(sorted(old), dtype=object)
    for c in new:
        if c in old:
            out[c] = ("same", c)
            continue
        a = _leaf_ancestor(c, old)
        if a is not None:
            out[c] = ("child_of", a)
        else:  # descendants of c in old: identifier range of c
            lo, hi = c - (_lsb(c) - 1), c + (_lsb(c) - 1)
            i0, i1 = np.searchsorted(old_sorted, lo), np.searchsorted(old_sorted, hi, side="right")
            out[c] = ("parent_of", list(old_sorted[i0:i1]))
    return out
