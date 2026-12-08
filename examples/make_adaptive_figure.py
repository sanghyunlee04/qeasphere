"""Prototype figure: variable-resolution mesh by local equal-mass bisection.

Usage:  python examples/make_adaptive_figure.py <output_dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from qeasphere.adaptive import adaptive_refine, tanh_density  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "area"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, BLUE = "#1f1f1e", "#6b6a64", "#2a78d6"
plt.rcParams.update({"font.family": "serif", "font.size": 8})


def frame(lon0, lat0):
    lon, lat = np.radians([lon0, lat0])
    c = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    e = np.cross([0.0, 0.0, 1.0], c)
    e /= np.linalg.norm(e)
    return c, e, np.cross(c, e)


def edges(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def draw(ax, v, f, centre, gnomonic=False, half=None):
    c, e1, e2 = frame(*centre)
    E = edges(f)
    p, q = v[E[:, 0]], v[E[:, 1]]
    if gnomonic:
        keep = (p @ c > 0.5) & (q @ c > 0.5)
        p, q = p[keep] / (p[keep] @ c)[:, None], q[keep] / (q[keep] @ c)[:, None]
    else:
        keep = (p @ c > 0) & (q @ c > 0)
        p, q = p[keep], q[keep]
    segs = np.stack([np.column_stack([p @ e1, p @ e2]), np.column_stack([q @ e1, q @ e2])], axis=1)
    ax.add_collection(LineCollection(segs, colors=INK, linewidths=0.25))
    if gnomonic:
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
    else:
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, edgecolor=MUTED, lw=0.6))
        ax.set_xlim(-1.03, 1.03)
        ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED if gnomonic else "none")


fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), gridspec_kw={"hspace": 0.12, "wspace": 0.05})
for k, ratio in enumerate((2, 4, 8)):
    rho = tanh_density(ratio=ratio)
    v, f = adaptive_refine("icosahedron", rho, 8000, split=SPLIT)
    draw(axes[0, k], v, f, (127.5, 25.0))
    axes[0, k].set_title(f"resolution ratio {ratio}  ($N$ = {len(v):,})", fontsize=8)
    draw(axes[1, k], v, f, (127.5, 36.5), gnomonic=True, half=np.tan(np.radians(30)))
fig.savefig(OUT / f"Figure_adaptive_{SPLIT}.png", dpi=250, bbox_inches="tight")
fig.savefig(OUT / f"Figure_adaptive_{SPLIT}.pdf", bbox_inches="tight")
print("adaptive figure written")
