import math

import numpy as np
import pytest

from qeasphere import (
    area_statistics,
    covering_radius,
    expected_counts,
    fibonacci_sphere,
    log_energy,
    separation_distance,
    smale_c,
    subdivide,
)
from qeasphere.geometry import equal_area_split_point, normalize, triangle_area

# Vertex counts from Table 3 of the manuscript (levels 0-15).
TABLE3 = {
    "tetrahedron": [4, 8, 14, 26, 50, 98, 194, 386, 770, 1538, 3074, 6146, 12290, 24578, 49154, 98306],
    "octahedron": [6, 14, 26, 50, 98, 194, 386, 770, 1538, 3074, 6146, 12290, 24578, 49154, 98306, 196610],
    "icosahedron": [12, 32, 62, 122, 242, 482, 962, 1922, 3842, 7682, 15362, 30722, 61442, 122882, 245762, 491522],
}


@pytest.mark.parametrize("solid", list(TABLE3))
def test_counts_match_table3_and_formula(solid):
    for level, nv in enumerate(TABLE3[solid]):
        assert expected_counts(solid, level)[0] == nv
    for level in range(0, 10):
        m = subdivide(solid, level)
        assert (m.n_vertices, m.n_faces) == expected_counts(solid, level)
        assert m.info.get("nonconforming_edges", 0) == 0
        # no duplicated vertices
        assert separation_distance(m.vertices) > 1e-4


def test_closed_form_split_matches_bisection():
    rng = np.random.default_rng(1)
    a, b, c = (normalize(rng.normal(size=(500, 3))) for _ in range(3))
    # keep moderately shaped triangles and split the longest side bc
    d1 = equal_area_split_point(a, b, c, "closed_form")
    d2 = equal_area_split_point(a, b, c, "bisection")
    ok = triangle_area(a, b, c) > 1e-3
    assert np.max(np.linalg.norm(d1 - d2, axis=1)[ok]) < 1e-9
    assert np.allclose(triangle_area(a, b, d1), triangle_area(a, d1, c), atol=1e-10)


@pytest.mark.parametrize("solid,exact_up_to", [("tetrahedron", 5), ("icosahedron", 4)])
def test_exactly_equal_areas_at_low_levels(solid, exact_up_to):
    for level in range(1, exact_up_to + 1):
        m = subdivide(solid, level)
        s = area_statistics(m.vertices, m.faces)
        assert s["max_over_min"] == pytest.approx(1.0, abs=1e-9)
        total = triangle_area(*(m.vertices[m.faces[:, k]] for k in range(3))).sum()
        assert total == pytest.approx(4 * math.pi, rel=1e-12)


def test_tetrahedron_next_level_equals_octahedron():
    for n in (2, 4, 6):
        t = subdivide("tetrahedron", n + 1).vertices
        o = subdivide("octahedron", n).vertices
        assert log_energy(t) == pytest.approx(log_energy(o), abs=1e-8)


@pytest.mark.parametrize("dual,primal", [("cube", "octahedron"), ("dodecahedron", "icosahedron")])
def test_duals_coincide_from_level_two(dual, primal):
    for level in (2, 4):
        assert log_energy(subdivide(dual, level).vertices) == pytest.approx(
            log_energy(subdivide(primal, level).vertices), abs=1e-8
        )


def test_reshaping_reproduces_lee_mortari_2017_fig8():
    # 75 % of triangles within +-2.5 % of the mean area at level 5
    m = subdivide("icosahedron", 5, reshape=True)
    assert area_statistics(m.vertices, m.faces)["within_0.025"] == pytest.approx(0.75)
    assert m.info["flipped_pairs"] == m.n_faces // 4


def test_octahedron_covering_and_separation():
    v = subdivide("octahedron", 0).vertices
    assert separation_distance(v, chordal=False) == pytest.approx(math.pi / 2)
    assert covering_radius(v, chordal=False) == pytest.approx(math.acos(1 / math.sqrt(3)))
    assert separation_distance(v) == pytest.approx(math.sqrt(2))


def test_truncated_smale_reference_gives_negative_c():
    x = fibonacci_sphere(3000)
    v = log_energy(x)
    assert smale_c(x, include_linear_term=False, energy=v) < 0
    assert smale_c(x, include_linear_term=True, energy=v) > 0


def test_mesh_ratio_matches_hardin_2016_tables():
    from qeasphere import healpix_centers, mesh_ratio
    # Hardin, Michaels & Saff (2016), Table 2 (Fibonacci) and Table 4 (HEALPix)
    assert mesh_ratio(fibonacci_sphere(1001)) == pytest.approx(0.882139, abs=2e-3)
    assert mesh_ratio(healpix_centers(10)) == pytest.approx(0.969599, abs=2e-3)


def test_adaptive_refinement_is_conforming_and_follows_density():
    from qeasphere.adaptive import adaptive_refine, tanh_density

    rho = tanh_density(ratio=4.0)
    v, f = adaptive_refine("icosahedron", rho, 2000)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert np.all(counts == 2)  # closed, no hanging vertices
    assert len(v) - len(counts) + len(f) == 2  # Euler characteristic of the sphere
    vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))
    assert np.all(vol > 0)  # consistently oriented


def test_adaptive_refinement_with_constant_density_is_uniform_level():
    from qeasphere import subdivide
    from qeasphere.adaptive import adaptive_refine

    v, _ = adaptive_refine("icosahedron", lambda x: np.ones(len(x)), 482, reshape=False)
    ref = subdivide("icosahedron", 5).vertices
    assert len(v) == len(ref)
    d = np.min(np.linalg.norm(v[:, None, :] - ref[None, :, :], axis=2), axis=1)
    assert d.max() < 1e-9


# ---------------------------------------------------------------- DGGS index
def test_newest_vertex_bisection():
    from qeasphere.geometry import triangle_angles
    from qeasphere.subdivision import _initial_split, bisect
    v, f = _initial_split("icosahedron")
    newest = np.full(len(f), 2)
    for _ in range(10):
        ang = triangle_angles(v[f[:, 0]], v[f[:, 1]], v[f[:, 2]])
        assert np.all(np.argmax(ang, axis=1) == newest)
        v, f, _ = bisect(v, f)
        n = len(f) // 2
        newest = np.concatenate([np.full(n, 2), np.full(n, 1)])


def test_dggs_vertices_match_uniform_mesh():
    from scipy.spatial import cKDTree
    from qeasphere import dggs
    from qeasphere.subdivision import _initial_split, bisect
    v, f = _initial_split("icosahedron")
    for _ in range(6):
        v, f, _ = bisect(v, f)
    ids = list(dggs.cells_at_level(6))
    assert len(ids) == len(f)
    V = np.array([dggs.vertices(c) for c in ids]).reshape(-1, 3)
    assert cKDTree(v).query(V)[0].max() < 1e-12


def test_dggs_ids_and_neighbours():
    from qeasphere import dggs
    c = dggs.make_id(17, (1, 0, 1, 1, 0))
    assert dggs.digits(c) == (1, 0, 1, 1, 0) and dggs.level(c) == 5 and dggs.root(c) == 17
    assert all(dggs.parent(ch) == c for ch in dggs.children(c))
    assert dggs.from_token(dggs.to_token(c)) == c
    for cid in dggs.cells_at_level(5):
        for e in range(3):
            n, en = dggs.neighbor(cid, e)
            assert dggs.neighbor(n, en) == (cid, e)
            a = dggs.vertices(cid)[[(e + 1) % 3, (e + 2) % 3]]
            b = dggs.vertices(n)[[(en + 2) % 3, (en + 1) % 3]]
            assert np.abs(a - b).max() < 1e-12


def test_dggs_point_location():
    from qeasphere import dggs
    rng = np.random.default_rng(3)
    P = rng.normal(size=(100, 3))
    P /= np.linalg.norm(P, axis=1)[:, None]
    for p in P:
        c = dggs.cell_from_point(p, 15)
        assert dggs.level(c) == 15
        assert dggs._inside(p, dggs.vertices(c), tol=1e-12)
        assert dggs.parent(c) == dggs.cell_from_point(p, 14)


def test_dggs_vectorised_lookup_and_fine_levels():
    from qeasphere import dggs
    rng = np.random.default_rng(5)
    P = rng.normal(size=(5000, 3))
    P /= np.linalg.norm(P, axis=1)[:, None]
    for lev in (8, 12, 20, 30):
        ids = dggs.cells_from_points(P, lev)
        tri = dggs.vertices_many(ids)
        s = np.stack([np.einsum("nj,nj->n", np.cross(tri[:, i], tri[:, (i + 1) % 3]), P)
                      for i in range(3)], 1)
        assert s.min() > -1e-14
        assert all(dggs.cell_from_point(P[i], lev) == int(ids[i]) for i in range(10))
    # below EXACT_LEVEL the midpoint rule stays within 1e-8 rad of the exact rule
    for c in map(int, dggs.cells_from_points(P[:5], 15)):
        assert np.abs(dggs.vertices(c) - np.array(dggs._verts_exact(c))).max() < 1e-8


def test_dggs_vertex_index_and_dual_cells():
    from scipy.spatial import SphericalVoronoi, cKDTree
    from qeasphere import dggs
    V, F = dggs._tables()
    for L in (3, 4):
        vids = dggs.vertex_ids_at_level(L)
        pts = np.array([dggs.vertex_point(w) for w in vids])
        nv = F[L].max() + 1
        assert len(vids) == nv == 2 + 30 * 2 ** L
        assert cKDTree(V[:nv]).query(pts)[0].max() == 0.0          # same vertices as the mesh
        prev = set(dggs.vertex_ids_at_level(L - 1))
        assert prev <= set(vids)                                    # nested vertex sets
        deg = np.bincount(F[L].ravel())
        idx = cKDTree(V[:nv]).query(pts)[1]
        assert all(len(dggs.vertex_cells(w, L)) == deg[i] for w, i in zip(vids, idx))
        ref = SphericalVoronoi(pts).calculate_areas()
        for w, a_ref in list(zip(vids, ref))[::5]:
            P = dggs.dual_cell(w, L)
            c = normalize(P.mean(axis=0)[None])[0]
            a = triangle_area(np.repeat(c[None], len(P), 0), P, np.roll(P, -1, 0)).sum()
            assert abs(a / a_ref - 1) < 1e-10
    # even levels: hexagons and 12 pentagons, also below EXACT_LEVEL
    c = dggs.cell_from_lonlat(127.0, 37.5, 20)
    assert sorted(len(dggs.dual_cell(w, 20)) for w in dggs.cell_vertex_ids(c)) == [6, 6, 6]
    rng = np.random.default_rng(7)
    P = rng.normal(size=(300, 3))
    P /= np.linalg.norm(P, axis=1)[:, None]
    vids = dggs.vertex_ids_at_level(6)
    pts = np.array([dggs.vertex_point(w) for w in vids])
    nn = cKDTree(pts).query(P)[1]
    assert all(dggs.vertex_from_point(p, 6) == vids[i] for p, i in zip(P, nn))


def test_dggs_variable_resolution_cell_sets():
    from qeasphere import dggs
    from qeasphere.adaptive import adaptive_refine, tanh_density
    rho = tanh_density(centre_lonlat=(127.5, 36.5), radius_deg=12.0, width_deg=4.0, ratio=4.0)
    V, F = adaptive_refine("icosahedron", rho, 1500, split="area", reshape=False)
    cells = dggs.adaptive_cells(rho, 1500)
    assert dggs.is_conforming(cells) and len({dggs.level(c) for c in cells}) > 2
    T = dggs.cell_vertices_mixed(sorted(cells))
    key = lambda X: {tuple(sorted(map(tuple, t))) for t in np.round(X * 1e10).astype(np.int64)}
    assert key(V[F]) == key(T)                                   # the paper's mesh, as cell ids
    assert abs(triangle_area(T[:, 0], T[:, 1], T[:, 2]).sum() - 4 * np.pi) < 1e-12
    # moved region: exact transfer through ancestors / descendants
    rho2 = tanh_density(centre_lonlat=(135.0, 30.0), radius_deg=12.0, width_deg=4.0, ratio=4.0)
    new = dggs.adaptive_cells(rho2, 1500)
    tm = dggs.transfer_map(cells, new)
    kinds = {k for k, _ in tm.values()}
    assert kinds == {"same", "child_of", "parent_of"}
    for c, (k, ref) in tm.items():
        if k == "child_of":
            assert dggs.level(ref) < dggs.level(c) and dggs._leaf_ancestor(c, {ref}) == ref
        if k == "parent_of":
            assert all(dggs._leaf_ancestor(x, {c}) == c for x in ref)
