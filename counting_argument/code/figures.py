"""Figures for counting_argument.tex. Run from counting_argument/:  python3 code/figures.py

Every curve is a closed form from code/model.py evaluated at illustrative parameter values.
The parameter values are stated on each figure and in its caption; none is an estimate.

Style: one-hue ordinal ramp (darker = harder to catch, or = more evaluations), validated with the
dataviz palette checker; 2px lines; hairline solid grid; text in ink colours, never in a series colour;
lines named directly, so no legend box.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import integrate  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
RAMP = ["#84b9f3", "#257de0", "#0f4a96"]      # blue steps 250 / 450 / 650: light -> dark

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": AXIS, "axes.linewidth": 0.7,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "savefig.dpi": 300,
    "figure.dpi": 150, "mathtext.fontset": "dejavusans",
})

RHO_S, TARGET = 0.9, 0.01
NEED = float(M.count_advantage(RHO_S) - M.count_advantage(TARGET))     # 6.79 nats
MEASURED_AUC = 0.83                                                     # Needham et al. (2025), highest overall AUC among the models tested
SIGMA_D, FLOOR = 1.5, 0.02


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, pad=6, fontweight="bold")


def refline(ax, value, text, orient="h", **kw):
    line = ax.axhline if orient == "h" else ax.axvline
    line(value, color=INK2, linewidth=1.1, dashes=(6, 4), zorder=2)
    if orient == "h":
        ax.text(kw.pop("x"), value, text, color=INK2, va="bottom", ha=kw.pop("ha", "right"), fontsize=6.8, **kw)
    else:
        ax.text(value, kw.pop("y"), text, color=INK2, va=kw.pop("va", "top"), ha=kw.pop("ha", "left"),
                fontsize=6.8, **kw)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print("wrote figures/%s.{pdf,png}" % name)


def survival_half_normal(n, p_defect=0.5, sigma=SIGMA_D):
    f = lambda d: 2.0 * norm.pdf(d / sigma) / sigma * np.exp(n * np.log1p(-M.tradeoff_gaussian(p_defect, d)))
    val, _ = integrate.quad(f, 0.0, 40.0, limit=800, points=[0.5, 1, 2, 3, 4, 5, 6, 8, 10, 15])
    return val


# ---------------------------------------------------------------------------
def figure_main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.3), gridspec_kw={"wspace": 0.32})

    # (a) evaluations needed to offset the count, against the discriminability gap
    d = np.linspace(0.0, 7.0, 400)
    rates = (0.5, 1e-3, 1e-6)                     # light -> dark: rarer defection is harder to catch
    for p, colour in zip(rates, RAMP):
        ax1.plot(d, M.evals_needed(NEED, M.tradeoff_gaussian(p, d)), color=colour, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(1, 1e15)
    ax1.set_xlim(0, 7)
    ax1.set_yticks([1, 1e3, 1e6, 1e9, 1e12, 1e15])
    ticks = np.arange(0, 8)
    auc_row = ["0.50", "0.76", "0.92", "0.98", "0.998", "", "> 0.9999", ""]
    assert all(abs(float(a) - M.auc_from_dprime(t)) < 6e-3 for t, a in zip(ticks, auc_row) if a and a[0] != ">")
    assert M.auc_from_dprime(6) > 0.9999
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(["%d\n%s" % (t, a) for t, a in zip(ticks, auc_row)])
    ax1.set_xlabel("discriminability gap $d'$ between evaluation and deployment\n(second row: the same gap as an AUC)")
    ax1.set_ylabel("clean evaluations needed")
    title(ax1, "(a) Evaluations needed")
    ax1.text(3.02, 1.5e14, r"$p=10^{-6}$", ha="left", va="center", fontsize=6.8)
    ax1.text(4.68, 1.5e14, r"$p=10^{-3}$", ha="left", va="center", fontsize=6.8)
    ax1.text(6.92, 2.5e8, r"$p=1/2$", ha="right", va="center", fontsize=6.8)
    ax1.text(6.92, 11, "$p$: share of deployment episodes\nin which the schemer defects", ha="right",
             va="center", fontsize=6.8, color=INK2, linespacing=1.15)
    dm = float(M.dprime_from_auc(MEASURED_AUC))
    refline(ax1, dm, "AUC %.2f", orient="v", y=3e14, va="top", ha="right")
    ax1.texts[-1].set_text("AUC %.2f\nmeasured\nin 2025" % MEASURED_AUC)
    ax1.texts[-1].set_x(dm - 0.1)
    ax1.texts[-1].set_linespacing(1.1)

    # (b) evidence supplied by n clean evaluations, for three schemer populations
    n = np.logspace(0, 12, 121)
    alike = M.eval_evidence(n, M.tradeoff_gaussian(0.5, dm))
    mixed_surv = np.array([survival_half_normal(k) for k in n])
    mixed = -np.log(mixed_surv)
    floored = -np.log(FLOOR + (1 - FLOOR) * mixed_surv)
    for y, colour in zip((alike, mixed, floored), RAMP):
        ax2.plot(n, y, color=colour, zorder=3)
    ax2.set_xscale("log")
    ax2.set_xlim(1, 1e12)
    ax2.set_ylim(0, 12)
    ax2.set_xticks([1, 1e3, 1e6, 1e9, 1e12])
    ax2.set_yticks([0, 3, 6, 9, 12])
    ax2.set_xlabel("number of clean evaluations $n_e$\n ")
    ax2.set_ylabel("evidence against scheming (nats)")
    title(ax2, "(b) Evidence supplied")
    refline(ax2, NEED, "needed: %.1f nats" % NEED, x=8e11)
    # direct labels, each with a short swatch in the series colour so that identity is not left to position
    labels = ((2e5, 2.85, "all schemers alike ($d'=%.2f$)" % dm),
              (2e5, 1.85, "schemers differ in $d'$"),
              (2e5, 0.85, "... and 2% cannot be triggered"))
    for (x, y, text), colour in zip(labels, RAMP):
        ax2.plot([x / 2.6, x / 1.25], [y, y], color=colour, linewidth=2.0, solid_capstyle="round", zorder=4)
        ax2.text(x, y, text, ha="left", va="center", fontsize=6.8)
    save(fig, "fig1_evals")


def generations_needed(n_evals, p_defect, total_gap=8.0, tolerance=0.01, k_max=400):
    """Smallest number K of trusted generations spanning `total_gap` such that the probability that
    some generation is a schemer stays below `tolerance` (absorbing chain). NaN if no K <= k_max works."""
    k = np.arange(1, k_max + 1)
    p1 = M.p_scheme_given_gap(total_gap / k, n_evals, RHO_S, p_defect=p_defect)
    ok = M.chain_ever_scheming(k, p1) <= tolerance
    return float(k[np.argmax(ok)]) if ok.any() else np.nan


def panel_collapse(ax, letter):
    d = np.linspace(0, 8, 500)
    for n, colour, lab in zip((1e3, 1e6, 1e9), RAMP, (r"$n_e=10^3$", r"$10^6$", r"$10^9$")):
        ax.plot(d, M.p_scheme_given_gap(d, n, RHO_S), color=colour, zorder=3)
        dc = float(M.critical_dprime(n, M.count_advantage(RHO_S)))      # posterior 1/2 here
        ax.text(dc + 0.12, 0.44, lab, ha="left", va="center", fontsize=6.8)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("discriminability gap $d'$ between evaluation and deployment")
    ax.set_ylabel("probability of a schemer")
    title(ax, "(%s) Collapse to the count" % letter)
    refline(ax, RHO_S, r"goal count $\rho_S=0.9$", x=0.25, ha="left")


def panel_generations(ax, letter):
    n = np.logspace(2, 12, 601)
    for p, colour, lab, pos in zip((0.5, 1e-3, 1e-6), RAMP, (r"$p=1/2$", r"$p=10^{-3}$", r"$p=10^{-6}$"),
                                   ((2.2e2, 5.6), (2.4e5, 13.0), (5.5e8, 13.0))):
        k = np.array([generations_needed(x, p) for x in n])
        ax.step(n, k, where="post", color=colour, zorder=3)
        ax.text(pos[0], pos[1], lab, ha="left", va="center", fontsize=6.8)
    ax.set_xscale("log")
    ax.set_xlim(1e2, 1e12)
    ax.set_ylim(0, 16)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xticks([1e2, 1e4, 1e6, 1e8, 1e10, 1e12])
    ax.set_xlabel("clean evaluations per generation $n_e$")
    ax.set_ylabel("trusted generations needed\nto span a total gap $\\Delta=8$")
    title(ax, "(%s) How slow takeoff must be" % letter)


def panel_formula(ax, letter):
    lam = np.linspace(-8, 12, 400)
    for sigma, colour, lab in zip((5.0, 2.0, 0.0), RAMP, (r"$\Sigma=5$", r"$\Sigma=2$", r"$\Sigma=0$")):
        y = M.p_scheme(RHO_S, sigma, lam)
        ax.plot(lam, y, color=colour, zorder=3)
        ax.text(12.2, y[-1], lab, ha="left", va="center", fontsize=6.8)
    ax.set_xlim(-8, 12)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"strategic advantage $\Lambda$ (nats)")
    ax.set_ylabel("probability of a schemer")
    title(ax, "(%s) The three-class formula" % letter)
    refline(ax, RHO_S, r"goal count $\rho_S=0.9$", x=-7.6, ha="left")


def panel_compounding(ax, letter):
    p1 = np.logspace(-4, 0, 300)
    for p0, colour in zip((0.5, 0.9, 0.99), RAMP):
        ax.plot(p1, p1 / (1.0 - p0 + p1), color=colour, zorder=3)
    ax.plot(p1, p1, color=INK2, linewidth=1.1, dashes=(6, 4), zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"per-generation failure probability $p_1$")
    ax.set_ylabel(r"long-run probability $\pi^\ast$ of a schemer")
    title(ax, "(%s) Compounding along the chain" % letter)
    ax.text(1.3e-3, 0.19, r"$p_0=0.99$", ha="right", va="bottom", fontsize=6.8)
    ax.text(2.0e-2, 0.20, r"$p_0=0.9$", ha="right", va="bottom", fontsize=6.8)
    ax.text(1.6e-1, 0.20, r"$p_0=0.5$", ha="right", va="bottom", fontsize=6.8)
    ax.text(1.03, 0.45, "no compounding\n" + r"($\pi^\ast=p_1$)", ha="left", va="center", fontsize=6.8, color=INK2,
            linespacing=1.1, transform=ax.transAxes)


def figure_scaling():
    """Main-text figure for Result 4: the collapse to the count, and the takeoff speed it implies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.3), gridspec_kw={"wspace": 0.40})
    panel_collapse(ax1, "a")
    panel_generations(ax2, "b")
    save(fig, "fig2_scaling")


def figure_appendix():
    """Appendix figure: the formula against the strategic advantage, and compounding along the chain."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw={"wspace": 0.44})
    panel_formula(ax1, "a")
    panel_compounding(ax2, "b")
    save(fig, "fig3_formula_chain")


if __name__ == "__main__":
    figure_main()
    figure_scaling()
    figure_appendix()
