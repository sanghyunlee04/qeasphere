# QEAS DGGS: design notes

Status: prototype (`src/qeasphere/dggs.py`), 7 DGGS tests in `tests/test_qeasphere.py`.

## Key structural fact

The icosahedral quasi-equal area subdivision of Lee and Mortari (2017) is a
**newest-vertex bisection** (NVB): at every level the largest angle of every
triangle is at its newest vertex (checked to level 13; the smallest angular
margin is 4.8 degrees, so the rule is not a numerical coincidence). The split
side is therefore determined combinatorially, and the hierarchy is a forest of
60 binary trees (aperture 2).

## Cells, identifiers, operations

| Item | Choice |
|---|---|
| Cell | NVB triangle (v0 newest, CCW); children (d, v0, v1), (d, v2, v0) |
| Roots | 60 level-1 triangles (icosahedron faces trisected) |
| Identifier | 64-bit, S2-like: 6-bit root, k path bits, sentinel bit; max 57 bisections |
| parent / children / level | bit operations, O(1) |
| neighbours | recursive rule in index space (sibling, child of base neighbour, child of leg neighbour), O(k) with memoisation |
| vertices | exact 2017 rule (normalised mean of the two equal-area points of the diamond) stored as vectorised tables down to EXACT_LEVEL = 12 (0.25 s to build, identical to the paper's meshes); below, great-circle midpoint split (area imbalance < 2.3e-6 per split, vertices within 1e-9 rad of the exact rule at level 16) |
| point -> cell | vectorised descent, one great-circle side test per level: 3.6 us/point (level 5) to 7.8 us/point (level 45) in NumPy |

| vertex id | smaller id of the two cells of the diamond whose split creates it; 32 level-0 vertices numbered (i<<1)\|1. Vertex sets nested across levels |
| vertex operations | `cell_vertex_ids`, `vertex_point`, `vertex_cells` (CCW ring), `vertex_neighbors`, `vertex_ids_at_level`, `vertex_from_point` |
| dual (point-centred) cell | spherical Voronoi cell of the vertex among the vertices of the level (`dual_cell`, half-plane clipping in the gnomonic plane, candidates = mesh 2-ring) |

Verified: vertices identical (distance 0) to `subdivision.bisect` for levels 0-8;
neighbour relation symmetric with shared edges; point location correct for random points.

## Dual cells (measured, levels 2-12)

The bisection mesh is **not** Delaunay (diamond bases violate the empty-circle test), so dual cells are
computed as Voronoi cells, not from the incident triangles. `dual_cell` agrees with
`scipy.spatial.SphericalVoronoi` to 1e-12 in area; `vertex_from_point` agrees with a k-d tree.

- Even levels (N = 2 + 30·4^m, the class II geodesic topology T = 3·4^m): 12 pentagons + hexagons,
  centres nested (aperture 4 between even levels).
  Hexagons: area CV 0.19 %, max/min 1.022 (level 8-12). Pentagons: 0.896 of the mean hexagon area.
  All cells: CV 0.22 %, max/min 1.132 (the ratio is set by the pentagons).
- Odd levels (N = 2 + 60·4^m; T = 6·4^m is not a geodesic number): 30 quadrilaterals, 12 decagons,
  max/min 1.61. Dual cells are meant for even levels.

## Variable resolution as cell sets (measured)

A variable-resolution grid is a conforming set of cell ids of mixed levels (`adaptive_cells`,
`split_cell` with newest-vertex closure, `is_conforming`). With the rule of `adaptive.adaptive_refine`
(split cells whose mass exceeds (1 + tol) M) the cell sets are **identical** to the paper's
variable-resolution meshes: N* = 8000 at two centres (17,964 and 17,976 cells, levels 8-12) exactly;
N* = 20,000 at 80N (67,542 cells, levels 10-14) exactly with EXACT_LEVEL = 14 and within 6e-9 rad
with the default midpoint rule below level 12. Build time is the same (about 1.2 s for N* = 8000).

Moving region (`examples/moving_region_dggs.py`, track and density of Section 4.4, 12 steps):
per step 95.3-95.8 % of the cells keep their id; about 510 new cells lie inside an old cell and
about 265 contain old cells; `transfer_map` (from ids alone) takes 13 ms; a cell-average field
transferred through it (copy to children, area-weighted mean to parents) conserves the global
integral to 2e-15. No geometric intersection or interpolation is needed.

## Evaluation against other grids (`examples/dggs_evaluation.py`, results/dggs_evaluation.csv)

Metrics after Kimerling et al. 1999 and Gregory et al. 2008; about 2-4 x 10^4 cells per grid.
ISEA4T is built with our own Snyder ISEA implementation (`isea.py`, verified: vertices exact,
round trip 1e-14); its small area variation is the error of densifying curved edges.
ISEA4H (`isea4h` in the script): cells of the triangular lattice in each face plane (walls from edge
midpoints to triangle centroids), mapped face by face; checked: 10*4^k+2 cells, area sum 4 pi,
12 pentagons at exactly 5/6 of the hexagon area.

| Grid | aperture | area CV | area max/min | IPQ | spacing CV | wall offset |
|---|---|---|---|---|---|---|
| QEAS triangles L9 | 2 | 0.21 % | 1.008 | 0.507 | 23.6 % | 0.186 |
| Icosahedral midpoint (class I) | 4 | 8.6 % | 1.30 | 0.599 | 6.5 % | 0.005 |
| HTM | 4 | 24 % | 2.11 | 0.576 | 15.7 % | 0.007 |
| ISEA4T (projection) | 4 | 0.02 % | 1.004 | 0.598 | 6.1 % | 0.005 |
| QEAS hexagons L10 | 4 | 0.28 % | 1.132 | 0.899 | 5.3 % | 0.0011 |
| Class II, midpoint bisection | 4 | 1.11 % | 1.100 | 0.898 | 5.6 % | 0.0010 |
| Class I geodesic (Voronoi) | 4 | 8.4 % | 1.36 | 0.899 | 6.5 % | 0.0016 |
| ISEA4H res 6 (projection) | 4 | 0.29 % | 1.20 | 0.896 | 6.3 % | 0.0022 |
| H3 res 3 | 7 | 13 % | 2.37 | 0.905 | 7.2 % | 0.0018 |
| S2 level 6 | 4 | 15 % | 2.02 | 0.767 | 10.3 % | 0.0047 |
| rHEALPix res 4 (projection) | 9 | 0.006 % | 1.009 | 0.753 | 14.2 % | 0.0034 |
| Lat-lon 2 deg | - | 48 % | 57 | 0.667 | 35 % | 0.0017 |

Reading:
- Area: among grids built without a projection or optimisation, QEAS is the most uniform
  (triangles 40x lower CV than class I, 100x lower than HTM; hexagons 4x lower than class II midpoint,
  30x lower than class I, 50x lower than H3). Projection-based ISEA4T and rHEALPix are exact.
- Hexagons vs ISEA4H: equal overall (CV 0.28 % vs 0.29 %); QEAS max/min is lower (1.13 vs 1.20)
  because its pentagons are 0.90 of the hexagon area against 5/6; QEAS spacing CV is lower (5.3 vs 6.3 %).
- QEAS hexagon max/min (1.13) is set by the 12 pentagons; the class II midpoint grid has a smaller
  max/min (1.10) but 4x larger CV.
- Shape: QEAS triangles are right triangles (mean angles 34-57-90 on odd, 43-47-90 on even levels),
  so their compactness (0.51), centre spacing (CV 24 %) and wall-midpoint offset are worse than those of
  equilateral aperture-4 triangles. This is intrinsic to aperture 2. For shape-sensitive uses the
  hexagonal (point-centred) cells are the right choice; they match the best hexagonal grids in shape.

## Open items

1. (done) Speed: vectorised tables and descent.
2. Child order for a continuous space-filling curve (currently half of consecutive ids are edge-adjacent).
3. (done) Vertex index and Voronoi dual cells. Still to do: vectorised dual cells; compare the
   even-level point sets with standard class II geodesic grids (same topology).
4. (done) Variable resolution as mixed-level id sets; moving regions as id-set differences
   with exact conservative transfer.
5. (done) Evaluation (see above). ISEA4H measured (December 2026). Still open: point-location cost comparison.
6. (done) Literature check: see literature_dggs.md.
