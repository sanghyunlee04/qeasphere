"""Figure for the moving high-resolution region (results/moving_region.csv).

Usage:  python examples/make_moving_figure.py <output_dir>
"""

import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 1.5,
})

rows = list(csv.DictReader(open("results/moving_region.csv")))
if Path("results/moving_region_regen.csv").exists():
    rows += list(csv.DictReader(open("results/moving_region_regen.csv")))
series = [("QEAS regenerated", BLUE, "o", "QEAS, regenerated at every step (1.3 s)"),
          ("SCVT warm start, 10 it.", ORANGE, "s", "SCVT, warm start, 10 Lloyd iterations (1.6 s)"),
          ("SCVT warm start, 30 it.", AQUA, "^", "SCVT, warm start, 30 Lloyd iterations (4.7 s)"),
          ("SCVT warm start, 100 it.", MAGENTA, "D", "SCVT, warm start, 100 Lloyd iterations (16 s)"),
          ("SCVT regenerated, 300 it.", YELLOW, "v", "SCVT, regenerated, 300 Lloyd iterations (49 s)")]
panels = [("track_error_deg", "Offset of refined region (deg)"),
          ("ratio", "Resolution ratio outside / inside"),
          ("gamma_rho", r"Density-scaled mesh ratio $\gamma_\rho$")]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
for ax, (key, lab), tag in zip(axes, panels, "abc"):
    for name, col, mk, leg in series:
        pts = sorted((int(r["step"]), float(r[key])) for r in rows if r["method"] == name)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=4, label=leg,
                    zorder=5 if name.startswith("QEAS") else 3)
    ax.set_xlabel("Step (6 h)")
    ax.set_ylabel(lab)
    ax.set_title(f"({tag})", loc="left", fontsize=9)
axes[1].axhline(4.0, color=MUTED, ls=":", lw=1)
axes[2].set_yscale("log")
axes[2].set_yticks([1, 2, 4, 8])
axes[2].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
axes[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.22))
fig.tight_layout()
fig.savefig(OUT / "Figure_moving.pdf", bbox_inches="tight")
fig.savefig(OUT / "Figure_moving.png", dpi=300, bbox_inches="tight")
print("written", OUT / "Figure_moving.pdf")
