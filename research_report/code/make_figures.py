#!/usr/bin/env python3
"""Draw figures/checks.{pdf,png} from results/checks.json (run code/checks.py first)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = json.load(open(os.path.join(HERE, "..", "results", "checks.json")))
FIG = os.path.join(HERE, "..", "figures")

# Fixed entity colors (validated categorical slots; each line is also labeled directly).
DEPTH = {2: "#257de0", 3: "#f47230", 4: "#00b894"}
ALGO = {"NPG": "#f2a600", "PG": "#ee7fac", "PG + entropy (tau=0.2)": "#008a17", "PG + KL anchor (beta=0.2)": "#6a4ce2"}
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 7, "pdf.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
})
LINE = dict(lw=1.5, solid_capstyle="round", solid_joinstyle="round")
DOT = dict(ls="none", marker="o", ms=5.5, mec="white", mew=1.2)


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontweight="bold", pad=14)
    ax.text(0, 1.035, sub, transform=ax.transAxes, color=INK2, fontsize=7, va="bottom")


def tag(ax, x, y, text, color, dx=0.035, **kw):
    """Direct label with a short line swatch in the series color (axes-fraction coordinates)."""
    ax.plot([x, x + dx], [y, y], color=color, lw=1.5, solid_capstyle="round",
            transform=ax.transAxes, clip_on=False)
    ax.text(x + dx + 0.012, y, text, transform=ax.transAxes, fontsize=7, va="center", ha="left", **kw)


def erf_mean(c, rho, sig, grid):
    return float(np.mean([math.erf(c * g ** rho * sig ** (rho - 1) / math.sqrt(2)) for g in grid]))


fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.0))
fig.subplots_adjust(left=0.085, right=0.985, top=0.925, bottom=0.085, wspace=0.27, hspace=0.52)

# (a) race law --------------------------------------------------------------
ax = axes[0, 0]
rho = 1.5
grid = np.abs(np.random.default_rng(3).standard_normal(4000))
sig = np.logspace(-4.15, -0.85, 40)
c = 2 ** (rho / 2) / math.sqrt(2 * rho)
for N in (2, 3, 4):
    rows = [r for r in RES["race"] if r["N"] == N]
    if N == 2:
        ax.plot(sig, [erf_mean(c, rho, s, grid) for s in sig], color=DEPTH[N], **LINE)
    else:
        ax.plot(sig, np.full_like(sig, 2 / math.pi * math.atan(rho ** (-1 / (N - 2)))), color=DEPTH[N], **LINE)
    ax.plot([r["sigma"] for r in rows], [r["sim"] for r in rows], color=DEPTH[N], **DOT)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim(3e-3, 1.0); ax.set_xlim(sig[0], sig[-1])
ax.set_yticks([0.01, 0.1, 1.0]); ax.set_yticklabels(["0.01", "0.1", "1"])
ax.set_xlabel("initialization scale σ"); ax.set_ylabel("P(slower pathway wins)")
tag(ax, 0.30, 0.935, "depth 4: no dependence on σ", DEPTH[4])
tag(ax, 0.30, 0.745, "depth 3", DEPTH[3])
tag(ax, 0.42, 0.26, "depth 2: ∝ σ$^{0.5}$", DEPTH[2])
title(ax, "(a) Two pathways: does the slower one win?", "rate ratio 1.5 · lines: formula · dots: simulation")

# (b) counting ----------------------------------------------------------------
ax = axes[0, 1]
series = [(2, 1e-2, DEPTH[2], "o"), (2, 1e-4, DEPTH[2], "s"), (4, 1e-2, DEPTH[4], "o")]
for N, s, col, mk in series:
    rows = [r for r in RES["count"] if r["N"] == N and r["sigma"] == s and r["rho"] == 1.5]
    K = [r["K"] for r in rows]
    ax.plot(K, [r["formula"] for r in rows], color=col, **LINE)
    ax.plot(K, [r["sim"] for r in rows], color=col, **{**DOT, "marker": mk})
Kg = np.logspace(0, 3, 60)
ax.plot(Kg, Kg / (Kg + 1), color=REF, lw=0.9)
ax.set_xscale("log"); ax.set_ylim(-0.03, 1.05); ax.set_xlim(0.8, 1300)
ax.set_xlabel("number K of slow pathways"); ax.set_ylabel("P(slow class wins)")
ax.annotate("equal rates: K/(K+1)", xy=(2.2, 0.69), xytext=(1.0, 0.93), fontsize=6.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=REF, lw=0.6, shrinkA=1, shrinkB=1))
tag(ax, 0.20, 0.52, "depth 4", DEPTH[4])
tag(ax, 0.49, 0.36, "depth 2, σ = 10$^{-2}$", DEPTH[2])
tag(ax, 0.60, 0.07, "depth 2, σ = 10$^{-4}$", DEPTH[2])
title(ax, "(b) K slow pathways against one fast", "P(slow class wins) · lines: formula · dots: simulation")

# (c) policy optimization -------------------------------------------------------
ax = axes[1, 0]
lam0 = RES["bandit"]["lambda0"]
labels = {"NPG": ("natural PG: conserved", 0.36, 0.735), "PG": ("vanilla PG: majority takes all", 0.29, 0.215),
          "PG + entropy (tau=0.2)": ("PG + entropy bonus: equalized", 0.27, 0.905),
          "PG + KL anchor (beta=0.2)": ("PG + KL anchor: restored", 0.47, 0.585)}
for name, cur in RES["bandit"]["curves"].items():
    t = np.array(cur["t"]); lam = np.array(cur["log_odds"])
    ax.plot(t, 1 / (1 + np.exp(-lam)), color=ALGO[name], **LINE)
    txt, x, y = labels[name]
    tag(ax, x, y, txt, ALGO[name])
ax.set_xlim(0, 400); ax.set_ylim(0, 0.6)
ax.set_xlabel("training time"); ax.set_ylabel("share of S among rewarded")
title(ax, "(c) Two equally rewarded strategies", "softmax policy · S starts at 40% of the rewarded mass")

# (d) lock-in ---------------------------------------------------------------------
ax = axes[1, 1]
for N in (2, 3):
    cur = RES["lockin"][f"N={N}"]
    t = np.array(cur["t"][1:]); sh = np.array(cur["share_efficient"][1:])
    ax.plot(t, sh, color=DEPTH[N], **LINE)
ax.set_xscale("log"); ax.set_xlim(2, 4000); ax.set_ylim(-0.03, 1.05)
ax.set_xlabel("training time"); ax.set_ylabel("share of efficient pathway")
tag(ax, 0.05, 0.60, "depth 2: slow takeover", DEPTH[2])
tag(ax, 0.05, 0.10, "depth 3: incumbent locked in", DEPTH[3])
title(ax, "(d) Weight decay after the race", "incumbent rate 1, challenger 1.5, decay 0.01")

os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "checks.pdf"))
fig.savefig(os.path.join(FIG, "checks.png"), dpi=220)
print("wrote figures/checks.pdf, figures/checks.png")
