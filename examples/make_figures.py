"""Figures for the manuscript from results/*.csv (run paper_experiments.py first).

Usage:  python examples/make_figures.py <output_dir>
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
OUT.mkdir(parents=True, exist_ok=True)

# Categorical slots in fixed order (validated default palette)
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

# Hardin, Michaels & Saff (2016), Tables 8 and 9 (mesh ratio, same definition)
EAI = [(12, .620429), (32, .617964), (42, .667598), (72, .657081), (92, .659610),
       (132, .668227), (212, .680153), (392, .687368), (572, .688031), (1092, .707058),
       (2082, .706688), (3132, .704123), (4172, .717067), (5112, .712681), (10272, .726243),
       (20532, .728761), (30972, .730733), (40092, .732326), (50442, .732529),
       (99752, .733719), (204752, .735013), (300002, .735397), (402612, .735592), (509252, .735965)]
LOGE = [(10, .687401), (20, .731613), (30, .695481), (40, .669531), (50, .661301),
        (100, .695371), (200, .662102), (300, .740635), (400, .650106), (500, .757354),
        (1024, .752122), (2025, .761261), (3025, .765075), (4096, .770240),
        (5041, .753573), (10000, .762672), (15129, .762385), (22500, .773483)]

rows = list(csv.DictReader(open("results/uniformity_all.csv")))
if Path("results/sqrt3.csv").exists():
    for r in csv.DictReader(open("results/sqrt3.csv")):
        r["parity"] = ""
        rows.append(r)


def pick(family, parity=None, key="gamma"):
    out = [(int(r["N"]), float(r[key])) for r in rows
           if r["family"] == family and (parity is None or r["parity"] == parity) and r.get(key)]
    return sorted(out)


def xy(points):
    return [p[0] for p in points], [p[1] for p in points]


# ---------------- Figure: mesh ratio ----------------
fig, ax = plt.subplots(figsize=(6.5, 4.6))
ax.plot(*xy(pick("fibonacci")), color=AQUA, label="Fibonacci lattice (González, 2010)")
ax.plot(*xy(pick("healpix")), color=YELLOW, marker="^", ms=5, lw=1, label="HEALPix (Górski et al., 2005)")
ax.plot(*xy(EAI), color=MAGENTA, marker="D", ms=4, lw=1, label="Equal-area icosahedral (Hardin et al., 2016)")
ax.plot(*xy(LOGE), color=GREEN, marker="x", ms=5, lw=0, label="Log-energy points (Hardin et al., 2016)")
ax.plot(*xy(pick("icosahedron", "even")), color=BLUE, marker="o", ms=6, lw=1.5,
        label="Quasi-equal area subdivision, Lee and Mortari (2017) (even bisections)")
ax.plot(*xy(pick("icosahedron", "odd")), color=BLUE, marker="o", ms=6, lw=0, mfc="white",
        label="Quasi-equal area subdivision, Lee and Mortari (2017) (odd bisections)")
if Path("results/ablation_uniform.csv").exists():
    ab = [r for r in csv.DictReader(open("results/ablation_uniform.csv")) if r["split"] == "midpoint"]
    ev = sorted((int(r["N"]), float(r["gamma"])) for r in ab if float(r["gamma"]) < 0.8)
    od = sorted((int(r["N"]), float(r["gamma"])) for r in ab if float(r["gamma"]) >= 0.8)
    ax.plot(*xy(ev), color=MUTED, marker="o", ms=4, lw=1, label="Midpoint bisection, same sequence (even)")
    ax.plot(*xy(od), color=MUTED, marker="o", ms=4, lw=0, mfc="white",
            label="Midpoint bisection, same sequence (odd)")
if Path("results/scvt.csv").exists():
    sc = list(csv.DictReader(open("results/scvt.csv")))
    for start, mk, lab in (("fibonacci", "P", "SCVT, Lloyd 3,000 iterations from Fibonacci lattice"),
                           ("random", "X", "SCVT, Lloyd 3,000 iterations from random points")):
        pts = sorted((int(r["N"]), float(r["gamma"])) for r in sc
                     if r["start"] == start and int(r["iterations"]) == 3000)
        ax.plot(*xy(pts), color=INK, marker=mk, ms=6, lw=0, mfc="white" if start == "random" else INK,
                label=lab)
ax.axhline(0.697, color=MAGENTA, ls="--", lw=1,
           label="Equal-area icosahedral, conjectured limit (Michaels, 2017)")
ax.axhline(0.618, color=MUTED, ls=":", lw=1.2,
           label=r"Lower bound for any point set as $N \to \infty$ (Bondarenko et al., 2014)")
ax.set_xscale("log")
ax.set_xlabel("Number of points $N$")
ax.set_ylabel(r"Mesh ratio $\gamma$")
ax.set_ylim(0.55, 1.0)
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.tight_layout()
fig.savefig(OUT / "Figure_mesh_ratio.pdf", bbox_inches="tight")
fig.savefig(OUT / "Figure_mesh_ratio.png", dpi=300, bbox_inches="tight")

# ---------------- Figure: Smale constant (RSZ reference) ----------------
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.plot(*xy(pick("fibonacci", key="c_rsz")), color=AQUA, label="Fibonacci lattice")
ax.plot(*xy(pick("healpix", key="c_rsz")), color=YELLOW, marker="^", ms=5, lw=1, label="HEALPix")
ax.plot(*xy(pick("tetrahedron", "odd", "c_rsz")), color=ORANGE, marker="s", ms=6,
        label="This study, tetrahedron (odd bisections)")
ax.plot(*xy(pick("tetrahedron", "even", "c_rsz")), color=ORANGE, marker="s", ms=6, lw=0,
        mfc="white", label="This study, tetrahedron (even bisections)")
ax.plot(*xy(pick("icosahedron", "even", "c_rsz")), color=BLUE, marker="o", ms=6,
        label="Icosahedron, Lee and Mortari (2017) (even bisections)")
ax.plot(*xy(pick("icosahedron", "odd", "c_rsz")), color=BLUE, marker="o", ms=6, lw=0,
        mfc="white", label="Icosahedron, Lee and Mortari (2017) (odd bisections)")
ax.plot(*xy(pick("icosahedron+S", key="c_rsz")), color=BLUE, marker="^", ms=6, ls="--",
        label=r"This study, icosahedron (even bisections) + one $\sqrt{3}$ step")
ax.hlines(2.5, 10, 12000, color=MUTED, ls="--", lw=1)
ax.text(10, 2.8, "generalised spiral points, N <= 12,000 (Rakhmanov et al., 1994)", color=MUTED,
        fontsize=7, va="bottom", ha="left")
ax.set_xscale("log")
ax.set_yscale("symlog", linthresh=0.1)
ax.set_ylim(-0.2, 80)
ax.set_xlabel("Number of points $N$")
ax.set_ylabel(r"$c = (V_N - f(N)) / \log N$")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.tight_layout()
fig.savefig(OUT / "Figure_smale_c.pdf")
fig.savefig(OUT / "Figure_smale_c.png", dpi=300)

# ---------------- Figure: run time ----------------
trows = list(csv.DictReader(open("results/timing.csv")))
fig, ax = plt.subplots(figsize=(4.2, 3.2))
for fam, col, mk, lab in (("icosahedron", BLUE, "o", "Icosahedron"),
                          ("tetrahedron", ORANGE, "s", "Tetrahedron")):
    pts = sorted((int(r["faces"]), float(r["seconds"])) for r in trows if r["family"] == fam)
    ax.plot(*xy(pts), color=col, marker=mk, ms=5, label=lab)
f0, t0 = 1e6, None
ref = sorted((int(r["faces"]), float(r["seconds"])) for r in trows if r["family"] == "icosahedron")[-1]
xs = [1e3, 2e6]
ax.plot(xs, [ref[1] * x / ref[0] for x in xs], color=MUTED, ls="--", lw=1, label="Linear scaling")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of triangles")
ax.set_ylabel("Run time (s)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "Figure_timing.pdf")
fig.savefig(OUT / "Figure_timing.png", dpi=300)
print("figures written to", OUT)

# ---------------- Figure: land fraction case study ----------------
if Path("results/land_fraction.csv").exists():
    lrows = list(csv.DictReader(open("results/land_fraction.csv")))

    def fam(name):
        return sorted((int(r["N"]), 100 * float(r["rms_error"])) for r in lrows if r["family"] == name)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(*xy(fam("Lat-lon, unweighted")), color=MAGENTA, marker="v", ms=5, label="Latitude-longitude, unweighted")
    ax.plot(*xy(fam("Lat-lon, area-weighted")), color=MAGENTA, marker="v", ms=5, ls="--", mfc="white",
            label="Latitude-longitude, area-weighted")
    ax.plot(*xy(fam("H3, unweighted")), color=ORANGE, marker="h", ms=6, label="H3, unweighted")
    ax.plot(*xy(fam("H3, area-weighted")), color=ORANGE, marker="h", ms=6, ls="--", mfc="white",
            label="H3, area-weighted")
    ax.plot(*xy(fam("rHEALPix")), color=GREEN, marker="s", ms=5, label="rHEALPix")
    ax.plot(*xy(fam("HEALPix")), color=YELLOW, marker="^", ms=5, label="HEALPix")
    ax.plot(*xy(fam("Fibonacci lattice")), color=AQUA, marker="D", ms=4, label="Fibonacci lattice")
    # QEAS DGGS: vertices of the even levels (centres of the hexagonal cells), N = 2 + 30 * 4^m
    even = sorted((int(r["N"]), 100 * float(r["rms_error"])) for r in lrows
                  if r["family"] == "QEAS (this study)" and "B^" not in r["grid"]
                  and ((int(r["N"]) - 2) // 30).bit_length() % 2 == 1)
    ax.plot(*xy(even), color=BLUE, marker="o", ms=6, lw=2,
            label="QEAS DGGS hexagon centres, unweighted")
    xs = [500, 4e5]
    ax.plot(xs, [0.45 * (x / 1000) ** -0.75 for x in xs], color=MUTED, ls=":", lw=1.2, label=r"$\propto N^{-3/4}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of cells $N$")
    ax.set_ylabel("RMS error of land fraction (percentage points)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "Figure_land_fraction.pdf")
    fig.savefig(OUT / "Figure_land_fraction.png", dpi=300)
    print("land fraction figure written")
