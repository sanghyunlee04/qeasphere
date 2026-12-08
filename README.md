# qeasphere

A quasi-equal area discrete global grid system (DGGS) with variable resolution,
built from the quasi-equal area subdivision of the sphere (Lee and Mortari, 2017).

The icosahedral quasi-equal area subdivision is a newest-vertex bisection: a
forest of 60 binary trees (aperture 2) whose triangles have nearly equal areas
(coefficient of variation 0.2 %, largest-to-smallest ratio 1.008) without map
projection or iterative optimisation. This package turns it into a DGGS:

* **cells** with 64-bit identifiers, parent, child and neighbour operations in
  index space, and point location by one great-circle test per level;
* **vertices** with identifiers, nested across levels; their Voronoi cells are
  hexagons and 12 pentagons at every second level;
* **variable resolution** as sets of cells of mixed levels, with conforming
  closure and exact conservative transfer between two cell sets (moving regions);
* the original **point-set generator** for all five Platonic solids, with
  uniformity metrics (mesh ratio, logarithmic energy, Smale's constant) and
  reference point sets.

## Installation

```bash
git clone https://github.com/sanghyunlee04/qeasphere.git
cd qeasphere
python -m pip install -e ".[test]"          # library and tests
python -m pip install -e ".[examples]"      # also the packages used by the paper scripts
```

The library requires Python >= 3.9, NumPy and SciPy. The paper scripts also use
matplotlib, h3, s2sphere, rhealpixdggs and shapely (comparison grids and figures).

## Quick start: DGGS

```python
from qeasphere import dggs

cid = dggs.cell_from_lonlat(127.5, 36.5, 10)    # cell id at level 10
print(dggs.to_token(cid), dggs.level(cid))       # compact token, level
print(dggs.parent(cid), dggs.children(cid))      # hierarchy in index space
print(dggs.neighbors(cid))                       # the three edge neighbours
print(dggs.vertices(cid))                        # (3, 3) unit vectors

vid = dggs.vertex_from_point(dggs.center(cid), 10)   # nearest vertex (hexagon centre)
hexagon = dggs.dual_cell(vid, 10)                    # Voronoi cell, (k, 3) unit vectors

# variable resolution: cells of mixed levels following a density
from qeasphere.adaptive import tanh_density
rho = tanh_density(centre_lonlat=(127.5, 36.5), radius_deg=15, width_deg=5, ratio=4)
cells = dggs.adaptive_cells(rho, n_target=8000)
assert dggs.is_conforming(cells)
```

Main functions of `qeasphere.dggs`:

| group | functions |
|---|---|
| identifiers | `make_id`, `level`, `root`, `digits`, `parent`, `children`, `child_index`, `to_token`, `from_token` |
| topology | `neighbor`, `neighbors`, `ids_at_level`, `cells_at_level` |
| geometry | `vertices`, `vertices_many`, `center`, `set_exact_level` |
| point location | `cell_from_point`, `cells_from_points`, `cell_from_lonlat` |
| vertices and hexagons | `cell_vertex_ids`, `vertex_point`, `vertex_cells`, `vertex_neighbors`, `vertex_ids_at_level`, `dual_cell`, `vertex_from_point` |
| variable resolution | `root_cells`, `split_cell`, `adaptive_cells`, `is_conforming`, `cell_vertices_mixed`, `transfer_map` |

Vertices are computed exactly (equal-area splits) down to level 12 and by
midpoint splits below it; the area imbalance of a midpoint split there is
below 2.3e-6. Identifiers support levels up to 57 (cells of about 1 cm on Earth).

## Quick start: point sets

```python
from qeasphere import subdivide, expected_counts, area_statistics, mesh_ratio

mesh = subdivide("icosahedron", level=7)          # 1,922 vertices, 3,840 triangles
points = mesh.vertices                             # (N, 3) unit vectors
print(expected_counts("tetrahedron", 10))          # (3074, 6144)
print(area_statistics(mesh.vertices, mesh.faces))
print(mesh_ratio(points))
```

For level n >= 1 with a solid of f faces of p sides,
`faces = f * p * 2**(n-1)` and `vertices = 2 + faces / 2`.
`qeasphere.adaptive.adaptive_refine` builds variable-resolution meshes from a
density function.

## Reproducing the paper

Run from the repository root; each script writes to `results/`, and the
results used in the paper are included there. Figures are written to the
directory given as argument.

| paper item | script | output |
|---|---|---|
| Table: DGGS cell geometry (QEAS, ISEA4T, ISEA4H, H3, S2, rHEALPix, ...) | `examples/dggs_evaluation.py` | `results/dggs_evaluation.csv` |
| Newest-vertex property at all levels (Section 2) | `examples/nvb_margin.py` | `results/nvb_margin.csv` |
| Table: ablation, equal-area vs midpoint splits | `examples/ablation_midpoint.py` | `results/ablation_*.csv` |
| Figure: mesh ratio; Table: SCVT | `examples/paper_experiments.py`, `examples/scvt_comparison.py` | `results/uniformity_all.csv`, `results/scvt.csv` |
| Table: variable resolution vs SCVT | `examples/scvt_warmstart.py` (metrics from `examples/adaptive_vs_scvt.py`) | `results/scvt_warmstart.csv` |
| Moving region | `examples/moving_region.py`, `examples/moving_region_regen.py`, `examples/moving_region_dggs.py` | `results/moving_region*.csv` |
| Land fraction case study | `examples/case_land_fraction.py ne_50m_land.geojson` | `results/land_fraction.csv` |
| Typhoon Hinnamnor case study | `examples/case_typhoon.py bst_all.txt oisst_hinnamnor.nc` | `results/typhoon_hinnamnor.csv` |
| Figures | `examples/make_method_figure.py`, `make_dggs_figure.py`, `make_cell_figure.py`, `make_figures.py`, `make_adaptive_figure.py`, `make_moving_figure.py`, `make_typhoon_figure.py` | `Figure_*.pdf/png` |
| Tests | `python -m pytest` | |

The land fraction case study needs the public-domain Natural Earth 1:50m land
polygons (`ne_50m_land.geojson`, https://www.naturalearthdata.com).
The typhoon case study needs the JMA RSMC Tokyo best track (`bst_all.zip`, unzipped to
`bst_all.txt`) and NOAA OISST v2.1 for 27 August to 10 September 2022; the download
addresses are in the docstring of `examples/case_typhoon.py`.
ISEA4T and ISEA4H are built with the Snyder projection in `qeasphere.isea`.
Other scripts in `examples/` (counts and timing, the sqrt(3) variant, an RBF
interpolation test) are supplementary and not used in the paper.

## Citation

If you use this software, please cite the paper (see `CITATION.cff`) and
Lee and Mortari (2017).

* Lee, S., Mortari, D., 2017. Quasi-equal area subdivision algorithm for uniform
  points on a sphere with application to any geographical data distribution.
  Computers & Geosciences 103, 142-151. https://doi.org/10.1016/j.cageo.2017.03.012

## License

MIT, see `LICENSE`.
