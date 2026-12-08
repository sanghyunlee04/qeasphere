"""Quasi-equal area subdivision of Platonic spheres for uniform points on S^2."""

from .baselines import fibonacci_sphere, healpix_centers, lat_lon_grid, random_sphere
from .metrics import (
    angle_statistics,
    area_statistics,
    covering_radius,
    log_energy,
    mesh_ratio,
    separation_distance,
    smale_c,
    smale_reference,
)
from .polyhedra import SOLIDS, platonic_solid
from .subdivision import Mesh, bisect, expected_counts, reshape_obtuse, subdivide

__version__ = "1.0.0"

__all__ = [
    "Mesh",
    "SOLIDS",
    "angle_statistics",
    "area_statistics",
    "bisect",
    "covering_radius",
    "expected_counts",
    "fibonacci_sphere",
    "healpix_centers",
    "lat_lon_grid",
    "log_energy",
    "mesh_ratio",
    "platonic_solid",
    "random_sphere",
    "reshape_obtuse",
    "separation_distance",
    "smale_c",
    "smale_reference",
    "subdivide",
]
