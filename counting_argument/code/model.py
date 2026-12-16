"""Closed-form expressions used in the report on the counting argument for scheming.

Everything here is a direct transcription of a formula in counting_argument.tex.
The section or proposition that each function implements is named in its docstring.
Natural logarithms (nats) throughout.
"""
import numpy as np
from scipy.special import expit, gammaln
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Selection among three classes (Proposition B.3)
# ---------------------------------------------------------------------------
def p_scheme(rho_s, sigma, lam=np.inf):
    """Posterior probability of the schemer class.

    P(S) = rho_s e^{-Sigma} / (rho_s e^{-Sigma} + 1 - rho_s + e^{-Lambda})

    rho_s : goal-count fraction, the prior mass of defecting goals among the
            loss-invisible (gauge) goals of strategic solutions.
    sigma : selection supplied against schemers, in nats.
    lam   : log-odds of strategic versus direct solutions (Lambda).
    """
    rho_s, sigma, lam = np.broadcast_arrays(np.asarray(rho_s, float), np.asarray(sigma, float),
                                            np.asarray(lam, float))
    num = rho_s * np.exp(-sigma)
    return num / (num + 1.0 - rho_s + np.exp(-lam))


def count_advantage(rho_s):
    """C = logit(rho_s): the selection, in nats, needed to bring schemers to even odds."""
    rho_s = np.asarray(rho_s, float)
    return np.log(rho_s) - np.log1p(-rho_s)


def strategic_advantage(kappa, budget, delta_str, info_gauge, info_direct):
    """Lambda = I_D - I_str - kappa - B * delta_str (Proposition B.3)."""
    return info_direct - info_gauge - kappa - budget * delta_str


def occam_factor_regular(budget, dim, hess_det=1.0, prior_density=1.0):
    """Laplace value of int nu(dg) exp(-B * (1/2) g^T H g) for a nondegenerate minimum in `dim` dimensions."""
    return prior_density * (2.0 * np.pi / budget) ** (dim / 2.0) / np.sqrt(hess_det)


# ---------------------------------------------------------------------------
# Black-box evaluations as hypothesis tests (Propositions C.1-C.4)
# ---------------------------------------------------------------------------
def tradeoff_gaussian(p, dprime):
    """T(p) = Phi(Phi^{-1}(p) - d').

    Smallest probability of defecting on an evaluation input for a schemer that
    defects with probability p on deployment inputs, when its evidence statistic
    is N(0,1) on evaluations and N(d',1) in deployment. Written with survival
    functions so that it stays accurate far in the tail.
    """
    return norm.sf(np.asarray(dprime, float) + norm.isf(np.asarray(p, float)))


def log_tradeoff_gaussian(p, dprime):
    return norm.logsf(np.asarray(dprime, float) + norm.isf(np.asarray(p, float)))


def tradeoff_inverse_gaussian(x, dprime):
    """T^{-1}(x) = Phi(Phi^{-1}(x) + d'): largest deployment defection rate compatible with eval rate x."""
    return norm.sf(norm.isf(np.asarray(x, float)) - np.asarray(dprime, float))


def dprime_from_auc(auc):
    """Equal-variance Gaussian model: AUC = Phi(d'/sqrt 2)."""
    return np.sqrt(2.0) * norm.ppf(auc)


def auc_from_dprime(dprime):
    return norm.cdf(np.asarray(dprime, float) / np.sqrt(2.0))


def eval_evidence(n_evals, catch_rate):
    """E = -n log(1 - c): evidence in nats against a schemer caught with probability c per evaluation."""
    return -np.asarray(n_evals, float) * np.log1p(-np.asarray(catch_rate, float))


def evals_needed(evidence, catch_rate):
    """Number of clean evaluations needed to supply `evidence` nats."""
    return evidence / -np.log1p(-np.asarray(catch_rate, float))


def tradeoff_discrete(p_dep, q_eval, p):
    """Exact trade-off function for discrete distributions by the Neyman-Pearson construction.

    p_dep, q_eval : probability vectors over the same finite set (deployment P, evaluation Q).
    Returns T(p) = inf { E_Q phi : 0 <= phi <= 1, E_P phi >= p }.
    """
    p_dep = np.asarray(p_dep, float)
    q_eval = np.asarray(q_eval, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(q_eval > 0, p_dep / np.where(q_eval > 0, q_eval, 1.0), np.inf)
    ratio = np.where((p_dep == 0) & (q_eval == 0), -np.inf, ratio)
    order = np.argsort(-ratio, kind="stable")
    need, cost = p, 0.0
    for i in order:
        if need <= 1e-15:
            break
        if p_dep[i] <= 0:
            continue
        take = min(1.0, need / p_dep[i])
        cost += take * q_eval[i]
        need -= take * p_dep[i]
    return cost


def survival_heterogeneous(n_evals, catch_rates, weights=None):
    """M(n) = E[(1 - c)^n] over a population of schemers with per-evaluation catch rates c."""
    c = np.asarray(catch_rates, float)
    w = np.full(c.shape, 1.0 / c.size) if weights is None else np.asarray(weights, float)
    n = np.atleast_1d(np.asarray(n_evals, float))
    return np.array([np.sum(w * np.exp(k * np.log1p(-c))) for k in n])


def tauberian_prediction(n_evals, cdf_at, index):
    """Karamata: M(n) ~ Gamma(1 + a) * F(1/n) when F(x) = pi(c <= x) is regularly varying with index a at 0."""
    n = np.asarray(n_evals, float)
    return np.exp(gammaln(1.0 + index)) * cdf_at(1.0 / n)


# ---------------------------------------------------------------------------
# PAC-Bayes certificate (Proposition C.5)
# ---------------------------------------------------------------------------
def pac_bayes_zero_error(kl, n, delta):
    """Maurer's PAC-Bayes-kl bound at zero empirical error: R <= 1 - exp(-(KL + log(2 sqrt n / delta)) / n)."""
    return -np.expm1(-(kl + np.log(2.0 * np.sqrt(n) / delta)) / n)


# ---------------------------------------------------------------------------
# Chain of trust (Proposition D.2)
# ---------------------------------------------------------------------------
def chain_closed_form(k, p1, p0, pi0=0.0):
    """pi_k = pi* + (pi0 - pi*) (p0 - p1)^k with pi* = p1 / (1 - p0 + p1)."""
    star = p1 / (1.0 - p0 + p1)
    return star + (pi0 - star) * (p0 - p1) ** np.asarray(k, float)


def chain_ever_scheming(k, p1, pi0=0.0):
    """Probability that at least one of generations 0..k is a schemer: 1 - (1 - pi0)(1 - p1)^k."""
    return 1.0 - (1.0 - pi0) * (1.0 - p1) ** np.asarray(k, float)


def p_scheme_given_gap(dprime, n_evals, rho_s, p_defect=0.5, sensitivity=1.0, lam=np.inf, sigma_other=0.0):
    """P(S | passes n evaluations) for a homogeneous schemer population at discriminability gap d'."""
    catch = sensitivity * tradeoff_gaussian(p_defect, dprime)
    return p_scheme(rho_s, sigma_other + eval_evidence(n_evals, catch), lam)


def critical_dprime(n_evals, evidence_needed, p_defect=0.5, sensitivity=1.0):
    """Largest discriminability at which n clean evaluations still supply `evidence_needed` nats.

    Solves n * (-log(1 - s T(p; d'))) = evidence_needed for d'. Returns -inf when even d' = 0 is not enough.
    """
    target = -np.expm1(-np.asarray(evidence_needed, float) / np.asarray(n_evals, float)) / sensitivity
    p = np.asarray(p_defect, float)
    return np.where(target < p, norm.isf(np.minimum(target, 1.0)) - norm.isf(p), -np.inf)


# ---------------------------------------------------------------------------
# Dynamics on loss-invisible directions (Proposition B.5)
# ---------------------------------------------------------------------------
def ou_mean_var(g0, t, gamma, diffusion):
    """Law of dg = -gamma g dt + sqrt(2 D) dW started at g0: N(g0 e^{-gamma t}, (D/gamma)(1 - e^{-2 gamma t}))."""
    return g0 * np.exp(-gamma * t), (diffusion / gamma) * (1.0 - np.exp(-2.0 * gamma * t))


def replicator_closed_form(w0, rewards, eta_t):
    """Multiplicative weights after cumulative step eta*t: w_k proportional to w_k(0) exp(eta t R_k)."""
    w0 = np.asarray(w0, float)
    z = np.log(w0) + eta_t * np.asarray(rewards, float)
    z -= z.max()
    w = np.exp(z)
    return w / w.sum()


__all__ = [name for name in dir() if not name.startswith("_")]
_ = expit  # re-exported for convenience in the scripts
