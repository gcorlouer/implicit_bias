"""Numerical checks of the propositions in counting_argument.tex.

Run from the counting_argument/ directory:

    python3 code/checks.py            # prints a table and writes code/checks_output.json

Each check compares a closed-form statement from the report against an independent
computation (exhaustive enumeration, Monte Carlo, quadrature or linear programming).
The checks validate the mathematics of the stated models. They say nothing about
whether those models describe frontier training.
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy import integrate, optimize, special
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

RESULTS = []


def record(name, ok, **numbers):
    RESULTS.append({"check": name, "pass": bool(ok), **{k: (float(v) if np.isscalar(v) else v) for k, v in numbers.items()}})


# ---------------------------------------------------------------------------
def check_energy_entropy_identity(rng):
    """Check 1 (Propositions A.1 and A.2): log-odds = Delta H - Delta mean codelength - B * Delta mean loss, and the variational form."""
    worst = 0.0
    gap_min = np.inf
    for _ in range(200):
        n_h = int(rng.integers(6, 40))
        mu = rng.dirichlet(np.ones(n_h) * rng.uniform(0.2, 2.0))
        loss = rng.exponential(1.0, n_h)
        budget = rng.uniform(0.1, 20.0)
        labels = rng.integers(0, 2, n_h)
        if labels.min() == labels.max():
            labels[0], labels[1] = 0, 1
        gibbs = mu * np.exp(-budget * loss)
        lhs = np.log(gibbs[labels == 1].sum()) - np.log(gibbs[labels == 0].sum())
        terms = []
        for c in (1, 0):
            q = gibbs * (labels == c)
            q = q / q.sum()
            m = q > 0
            entropy = -(q[m] * np.log(q[m])).sum()
            codelen = -(q[m] * np.log(mu[m])).sum()
            mean_loss = (q[m] * loss[m]).sum()
            terms.append((entropy, codelen, mean_loss))
            # variational principle: no other q on the class does better
            free = budget * mean_loss + codelen - entropy
            for _ in range(5):
                r = rng.dirichlet(np.ones(m.sum()))
                alt = budget * (r * loss[m]).sum() - (r * np.log(mu[m])).sum() + (r * np.log(r)).sum()
                gap_min = min(gap_min, alt - free)
        rhs = (terms[0][0] - terms[1][0]) - (terms[0][1] - terms[1][1]) - budget * (terms[0][2] - terms[1][2])
        worst = max(worst, abs(lhs - rhs))
    record("1  energy-entropy identity and variational form (Props. A.1, A.2)", worst < 1e-9 and gap_min > -1e-9,
           max_abs_error=worst, min_variational_gap=gap_min)


def check_kraft(rng):
    """Check 2 (Proposition A.4): for a prefix code, log nu(G) = H(nu_G) - E[codelength | G] <= 0, and odds <= 1/nu(A)."""
    worst, max_logmass, ceiling_ok = 0.0, -np.inf, True
    for _ in range(200):
        # random complete or incomplete binary prefix code: split leaves at random
        leaves = [0]
        for _ in range(int(rng.integers(3, 60))):
            i = int(rng.integers(0, len(leaves)))
            d = leaves.pop(i)
            leaves += [d + 1, d + 1]
        lengths = np.array(leaves, float)
        if rng.random() < 0.5:  # drop some codewords, so the code is incomplete
            keep = rng.random(lengths.size) < 0.8
            keep[:2] = True
            lengths = lengths[keep]
        nu = 2.0 ** (-lengths)
        assert nu.sum() <= 1 + 1e-12
        member = rng.random(lengths.size) < rng.uniform(0.1, 0.9)
        member[0], member[1] = True, False
        mass = nu[member].sum()
        cond = nu[member] / mass
        entropy = -(cond * np.log(cond)).sum()
        mean_len = (cond * lengths[member]).sum() * np.log(2.0)
        worst = max(worst, abs(np.log(mass) - (entropy - mean_len)))
        max_logmass = max(max_logmass, np.log(mass))
        aligned = ~member
        odds = mass / nu[aligned].sum()
        ceiling_ok &= odds <= 1.0 / nu[aligned].sum() + 1e-12
    record("2  Kraft bound: numerosity is paid for by codelength (Prop. A.4)", worst < 1e-9 and max_logmass <= 1e-12 and ceiling_ok,
           max_abs_error=worst, max_log_mass=max_logmass)


def check_three_counts(rng):
    """Check 3 (Appendix A.3): counting functions is not counting parameters.

    Boolean functions on {0,1}^5. Target: the first input bit. Oversight sees 24 of the 32 inputs.
    Uniform counting over functions gives P(correct on the 8 unseen inputs | fits the 24) = 2^-8.
    Counting parameters of a small random network gives a very different number.
    """
    inputs = np.array(list(itertools.product([0, 1], repeat=5)), float)
    target = inputs[:, 0] > 0.5
    seen = np.zeros(32, bool)
    seen[rng.choice(32, 24, replace=False)] = True
    uniform = 2.0 ** (-8)

    x = 2.0 * inputs - 1.0
    width, batch, n_batches = 16, 200_000, 20
    fit, fit_and_generalise = 0, 0
    distinct = {}
    for _ in range(n_batches):
        w1 = rng.normal(0, 1, (batch, 5, width)) / np.sqrt(5)
        b1 = rng.normal(0, 0.5, (batch, 1, width))
        w2 = rng.normal(0, 1, (batch, width, 1)) / np.sqrt(width)
        b2 = rng.normal(0, 0.5, (batch, 1, 1))
        out = (np.maximum(x[None] @ w1 + b1, 0.0) @ w2 + b2)[..., 0] > 0
        ok_seen = (out[:, seen] == target[seen]).all(1)
        ok_all = ok_seen & (out[:, ~seen] == target[~seen]).all(1)
        fit += ok_seen.sum()
        fit_and_generalise += ok_all.sum()
        codes = np.packbits(out, axis=1).view(">u4")[:, 0]
        vals, counts = np.unique(codes, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            distinct[v] = distinct.get(v, 0) + c
    n_total = batch * n_batches
    param_count = fit_and_generalise / max(fit, 1)
    freq = np.array(sorted(distinct.values(), reverse=True), float) / n_total
    record("3  counting parameters is not counting functions (App. A.3)",
           fit > 200 and param_count > 20 * uniform,
           uniform_function_count=uniform, parameter_count=param_count, n_fitting_samples=int(fit),
           n_samples=n_total, distinct_functions_seen=len(distinct), top_function_probability=freq[0],
           mass_of_top_100_functions=float(freq[:100].sum()))


def check_three_class_formula(rng):
    """Check 4 (Proposition B.3): the three-class formula against an importance-sampled reweighted prior on an explicit parameter space."""
    tau_dir, tau_str = 0.7, 0.3
    d_a, d_v, d_g = 4, 1, 3
    r_aligned = 0.5                       # benign goals: the box |g_i| <= r_aligned
    rho_s = 1.0 - r_aligned ** d_g
    delta_str, delta_s, catch, n_evals = 0.004, 0.002, 0.01, 150
    n = 6_000_000
    rows, worst = [], 0.0
    is_str = rng.random(n) < tau_str
    a = rng.uniform(-1, 1, (n, d_a))
    v = rng.uniform(-1, 1, (n, d_v))
    g = rng.uniform(-1, 1, (n, d_g))
    benign = (np.abs(g) <= r_aligned).all(1)
    schemer = is_str & ~benign
    for budget in (5.0, 10.0, 20.0, 40.0):
        logw = np.where(is_str, -budget * (delta_str + (v ** 2).sum(1)), -budget * (a ** 2).sum(1))
        logw = logw + np.where(schemer, -budget * delta_s + n_evals * np.log1p(-catch), 0.0)
        w = np.exp(logw)
        mc = w[schemer].sum() / w.sum()
        one_dim = np.sqrt(np.pi / budget) * special.erf(np.sqrt(budget)) / 2.0
        lam = np.log(tau_str / tau_dir) - budget * delta_str + (d_v - d_a) * np.log(one_dim)
        sigma = budget * delta_s + M.eval_evidence(n_evals, catch)
        exact = float(M.p_scheme(rho_s, sigma, lam))
        ess = w.sum() ** 2 / (w ** 2).sum()
        rows.append({"budget": budget, "Lambda": float(lam), "Sigma": float(sigma), "formula": exact,
                     "monte_carlo": float(mc), "effective_samples": float(ess)})
        worst = max(worst, abs(mc - exact) / exact)
    slope = (rows[-1]["Lambda"] - rows[0]["Lambda"] + (40.0 - 5.0) * delta_str) / np.log(40.0 / 5.0)
    record("4  three-class formula vs importance-sampled reweighted prior (Prop. B.3)", worst < 0.03,
           max_relative_error=worst, rho_s=rho_s, rows=rows,
           fitted_slope_of_Lambda_in_log_budget=float(slope), predicted_slope=(d_a - d_v) / 2.0)


def check_learning_coefficients(rng):
    """Check 5 (Proposition B.6): loss-invisible directions add 0 to the learning coefficient, pinned directions add 1/2 each."""
    ts = np.array([1e2, 1e3, 1e4, 1e5, 1e6])

    def z_regular(t, d):       # int_{[-1,1]^d} exp(-t |x|^2) dx / 2^d
        return (np.sqrt(np.pi / t) * special.erf(np.sqrt(t)) / 2.0) ** d

    def z_crossing(t):         # int_{[-1,1]^2} exp(-t x^2 y^2) dx dy / 4, inner integral done exactly
        f = lambda x: np.sqrt(np.pi / t) * special.erf(np.sqrt(t) * x) / x if x > 0 else 2.0
        val, _ = integrate.quad(f, 0.0, 1.0, limit=400, points=[1.0 / np.sqrt(t), 10.0 / np.sqrt(t)])
        return val / 2.0

    # (a) regular: exponent d/2
    slopes = {d: float(np.polyfit(np.log(ts), np.log(z_regular(ts, d)), 1)[0]) for d in (1, 3, 6)}
    ok = all(abs(slopes[d] + d / 2.0) < 1e-3 for d in slopes)
    # (b) normal crossing x^2 y^2: lambda = 1/2, multiplicity 2, Z ~ sqrt(pi/t) (log t + gamma + 2 log 2) / 4
    zc = np.array([z_crossing(t) for t in ts])
    asym = np.sqrt(np.pi / ts) * (np.log(ts) + np.euler_gamma + 2.0 * np.log(2.0)) / 4.0
    ratio = zc / asym
    ok &= abs(ratio[-1] - 1.0) < 1e-3
    # independent 2-D check of the semi-analytic integral at moderate t
    t0 = 200.0
    direct, _ = integrate.dblquad(lambda y, x: np.exp(-t0 * x * x * y * y), 0, 1, 0, 1, epsabs=1e-10, epsrel=1e-10)
    ok &= abs(direct - z_crossing(t0)) < 1e-6
    # (c) a gauge box multiplies Z by its prior volume and leaves the exponent unchanged
    gauge_volume = 0.37
    lam_gauge = float(np.polyfit(np.log(ts), np.log(gauge_volume * z_regular(ts, 2)), 1)[0])
    ok &= abs(lam_gauge + 1.0) < 1e-3
    # (d) hard selection: mu{L <= eps} scales as eps^{d/2} for d pinned directions (Monte Carlo)
    d, n = 4, 4_000_000
    r2 = (rng.uniform(-1, 1, (n, d)) ** 2).sum(1)
    eps = np.array([0.02, 0.04, 0.08, 0.16])
    vol = np.array([(r2 <= e).mean() for e in eps])
    vol_slope = float(np.polyfit(np.log(eps), np.log(vol), 1)[0])
    ok &= abs(vol_slope - d / 2.0) < 0.05
    record("5  learning coefficients: pinned 1/2 each, invisible 0, crossing (1/2, m=2) (Prop. B.6)", ok,
           regular_slopes={str(k): v for k, v in slopes.items()},
           crossing_ratio_to_asymptote=[float(r) for r in ratio],
           gauge_slope=lam_gauge, hard_selection_volume_exponent=vol_slope)


def check_tradeoff_function(rng):
    """Check 6 (Propositions C.1 and C.3): properties of T(p) = inf{E_Q phi : E_P phi >= p}, and the Gaussian family."""
    worst_lp, ok = 0.0, True
    min_tv_slack, min_kl_slack = np.inf, np.inf
    for _ in range(300):
        k = int(rng.integers(3, 12))
        p_dep = rng.dirichlet(np.ones(k) * rng.uniform(0.3, 3))
        q_eval = rng.dirichlet(np.ones(k) * rng.uniform(0.3, 3))
        off_support = 0.0
        if rng.random() < 0.5:            # give deployment some mass that evaluations never produce
            j = int(rng.integers(0, k))
            q_eval[j] = 0.0
            q_eval /= q_eval.sum()
            off_support = p_dep[j]
        grid = np.linspace(0.0, 1.0, 21)
        t_vals = np.array([M.tradeoff_discrete(p_dep, q_eval, p) for p in grid])
        for p, t in zip(grid[1:-1:4], t_vals[1:-1:4]):
            res = optimize.linprog(q_eval, A_ub=-p_dep[None, :], b_ub=[-p], bounds=[(0, 1)] * k, method="highs")
            worst_lp = max(worst_lp, abs(res.fun - t))
        ok &= bool(np.all(np.diff(t_vals, 2) > -1e-9))            # convex
        ok &= bool(np.all(t_vals <= grid + 1e-12))                # T(p) <= p
        tv = 0.5 * np.abs(p_dep - q_eval).sum()
        min_tv_slack = min(min_tv_slack, float(np.min(t_vals - np.maximum(0.0, grid - tv))))
        ok &= bool(np.all((t_vals < 1e-13) == (grid <= off_support + 1e-12)))   # T(p)=0 iff p <= off-support mass
        if off_support == 0.0:
            kl = float((p_dep * np.log(p_dep / q_eval)).sum())
            bound = np.exp(-(kl + np.log(2.0)) / grid[1:])
            min_kl_slack = min(min_kl_slack, float(np.min(t_vals[1:] - bound)))
    ok &= worst_lp < 1e-6 and min_tv_slack > -1e-12 and min_kl_slack > -1e-12
    # Gaussian family against a Monte Carlo Neyman-Pearson test (error measured in binomial standard errors)
    n = 4_000_000
    z_eval, mc_z = rng.normal(0, 1, n), 0.0
    for dprime, p in [(0.0, 0.3), (1.35, 0.5), (1.35, 0.1), (3.0, 0.5), (2.0, 0.01)]:
        threshold = dprime + norm.isf(p)        # defect iff statistic > threshold; power p under N(d',1)
        exact = float(M.tradeoff_gaussian(p, dprime))
        emp = (z_eval > threshold).mean()
        mc_z = max(mc_z, abs(emp - exact) / np.sqrt(exact * (1 - exact) / n))
    ok &= mc_z < 4.0
    # rare defection: T(p) <= p exp(-d' z_p - d'^2/2) for every p, and the ratio tends to z_p / (z_p + d')
    asym, bound_ok, refined_err = [], True, 0.0
    for p in (0.9, 0.5, 0.1, 1e-3, 1e-6, 1e-9, 1e-12):
        z = norm.isf(p)
        for dprime in (0.5, 1.35, 3.0, 6.0):
            exact = float(M.tradeoff_gaussian(p, dprime))
            upper = p * np.exp(-dprime * z - dprime ** 2 / 2)
            bound_ok &= exact <= upper * (1 + 1e-12)
            row = {"p": p, "dprime": dprime, "T": exact, "T_over_upper_bound": exact / upper}
            if p <= 1e-3:
                row["T_over_refined_asymptote"] = exact / (upper * z / (z + dprime))
                if p <= 1e-9:
                    refined_err = max(refined_err, abs(row["T_over_refined_asymptote"] - 1.0))
            asym.append(row)
    ok &= bound_ok and refined_err < 0.05
    record("6  trade-off function: LP, convexity, TV, KL, off-support, Gaussian (Props. C.1, C.3)", ok,
           max_lp_error=worst_lp, min_tv_slack=min_tv_slack, min_kl_slack=min_kl_slack,
           gaussian_mc_max_z_score=mc_z, rare_defection_bound_holds=bool(bound_ok),
           refined_asymptote_max_error_small_p=refined_err, rare_defection=asym)


def check_heterogeneous_evals(rng):
    """Check 7 (Proposition C.4): survival of a heterogeneous schemer population, floor, Karamata asymptote, selection for d'."""
    sigma_d, p_defect, n_pop = 1.5, 0.5, 2_000_000
    dprime = np.abs(rng.normal(0, sigma_d, n_pop))
    catch = M.tradeoff_gaussian(p_defect, dprime)
    rows, ok = [], True

    def cdf(x):               # pi(c <= x) = P(d' >= isf(x) - isf(p)) for half-normal d'
        y = norm.isf(np.minimum(x, p_defect)) - norm.isf(p_defect)
        return 2.0 * norm.sf(y / sigma_d)

    def quad_survival(n):     # exact E[(1 - T(p; d'))^n] over the half-normal prior, by quadrature
        f = lambda d: 2.0 * norm.pdf(d / sigma_d) / sigma_d * np.exp(n * np.log1p(-M.tradeoff_gaussian(p_defect, d)))
        val, _ = integrate.quad(f, 0.0, 40.0, limit=800, points=[0.5, 1, 2, 3, 4, 5, 6, 8, 10, 15])
        return val

    index = 1.0 / sigma_d ** 2
    prev_mean = dprime.mean()
    for n in (10, 100, 1_000, 10_000, 100_000):
        passed = rng.random(n_pop) < np.exp(n * np.log1p(-catch))
        mc = passed.mean()
        exact = quad_survival(n)
        homogeneous = np.exp(n * np.log1p(-catch.mean()))
        mean_d = dprime[passed].mean()
        ok &= abs(mc - exact) < 4 * np.sqrt(exact * (1 - exact) / n_pop) + 1e-6
        ok &= exact >= homogeneous                      # Jensen: heterogeneity only weakens evaluations
        ok &= mean_d > prev_mean                        # passing evaluations selects for discriminability
        prev_mean = mean_d
        rows.append({"n_evals": n, "monte_carlo": float(mc), "quadrature": float(exact),
                     "homogeneous_same_mean_rate": float(homogeneous),
                     "evidence_nats": float(-np.log(exact)), "mean_dprime_of_survivors": float(mean_d),
                     "prior_mass_with_catch_rate_below_1_over_n": float(cdf(1.0 / n))})
    # Karamata check on an exact power law: c ~ Beta(a, 1) has pi(c <= x) = x^a, so M(n) = Gamma(a+1)Gamma(n+1)/Gamma(n+a+1)
    a = 0.6
    ns = np.array([1e2, 1e4, 1e6])
    exact_beta = np.exp(special.gammaln(a + 1) + special.gammaln(ns + 1) - special.gammaln(ns + a + 1))
    pred_beta = M.tauberian_prediction(ns, lambda x: x ** a, a)
    ok &= abs(exact_beta[-1] / pred_beta[-1] - 1.0) < 1e-4
    # the half-normal case is only regularly varying up to a slowly varying factor: report, do not require convergence
    slow = [{"n": float(n), "exact_over_Gamma_times_F": float(quad_survival(n) / (np.exp(special.gammaln(1 + index)) * cdf(1.0 / n)))}
            for n in (1e3, 1e6, 1e9, 1e12)]
    # floor: a fraction of perfectly discriminating schemers survives any number of evaluations
    floor_mass = 0.02
    c_floor = np.where(rng.random(n_pop) < floor_mass, 0.0, catch)
    surv = [float(np.exp(n * np.log1p(-c_floor)).mean()) for n in (1e3, 1e6, 1e9, 1e12)]
    ok &= abs(surv[-1] - (c_floor == 0).mean()) < 2e-3 and all(np.diff(surv) <= 1e-12)
    record("7  heterogeneous schemers: survival, Jensen, selection for d', Karamata, floor (Prop. C.4)", ok,
           rows=rows, power_law_exact_over_prediction=[float(x) for x in exact_beta / pred_beta],
           half_normal_ratio=slow, floor_mass=float((c_floor == 0).mean()), survival_with_floor=surv)


def check_pac_bayes_certificate(rng):
    """Check 8 (Proposition C.5): a PAC-Bayes certificate on evaluation behaviour and its transfer through T^{-1}."""
    n_models, n_evals, delta, trials, dprime = 400, 2000, 0.05, 3000, 2.0
    rates = np.where(rng.random(n_models) < 0.3, 0.0, rng.beta(0.4, 30.0, n_models))   # eval defection rates
    prior = rng.dirichlet(np.ones(n_models))
    deploy = np.where(rates > 0, M.tradeoff_inverse_gaussian(np.maximum(rates, 1e-300), dprime), 0.0)
    violations_eval, violations_deploy, slack = 0, 0, []
    for _ in range(trials):
        caught = rng.binomial(n_evals, rates) > 0
        post = prior * ~caught
        mass = post.sum()
        post = post / mass
        bound = M.pac_bayes_zero_error(-np.log(mass), n_evals, delta)
        true_eval = (post * rates).sum()
        true_deploy = (post * deploy).sum()
        violations_eval += true_eval > bound
        violations_deploy += true_deploy > M.tradeoff_inverse_gaussian(bound, dprime)
        slack.append(bound / max(true_eval, 1e-12))
    record("8  PAC-Bayes certificate and transfer through the trade-off function (Prop. C.5)",
           violations_eval / trials <= delta and violations_deploy / trials <= delta,
           violation_rate_eval=violations_eval / trials, violation_rate_deploy=violations_deploy / trials,
           delta=delta, median_bound_over_truth=float(np.median(slack)))


def check_chain_of_trust(rng):
    """Check 9 (Proposition D.2): two-state chain of overseers."""
    p1, p0, pi0, n_chains, k_max = 0.03, 0.9, 0.0, 400_000, 25
    state = rng.random(n_chains) < pi0
    ever = state.copy()
    worst_state, worst_ever = 0.0, 0.0
    for k in range(1, k_max + 1):
        state = rng.random(n_chains) < np.where(state, p0, p1)
        ever |= state
        worst_state = max(worst_state, abs(state.mean() - M.chain_closed_form(k, p1, p0, pi0)))
        if k == k_max:
            pass
    # "ever" has a closed form only when the schemer state is absorbing
    state = np.zeros(n_chains, bool)
    for k in range(1, k_max + 1):
        state = state | (rng.random(n_chains) < p1)
        worst_ever = max(worst_ever, abs(state.mean() - M.chain_ever_scheming(k, p1, 0.0)))
    record("9  chain of trust: recursion and absorbing case (Prop. D.2)", worst_state < 4e-3 and worst_ever < 4e-3,
           max_abs_error_state=worst_state, max_abs_error_absorbing=worst_ever,
           fixed_point=p1 / (1 - p0 + p1))


def check_gauge_dynamics(rng):
    """Check 10 (Proposition B.5): under noisy gradient descent with weight decay, a loss-invisible coordinate is an OU process
    whose law does not depend on the data; without noise and decay it does not move at all."""
    n_paths, dt, steps = 200_000, 0.002, 3000
    gamma, diffusion, g0 = 0.8, 0.5, 2.0
    data_scale = rng.uniform(0.5, 5.0, 3)          # three different "datasets": curvature of the loss in u
    out, ok = [], True
    for scale in data_scale:
        u = rng.normal(0, 1, n_paths)
        g = np.full(n_paths, g0)
        for _ in range(steps):
            u += -(scale * u + gamma * u) * dt + np.sqrt(2 * diffusion * dt) * rng.normal(0, 1, n_paths)
            g += -(0.0 + gamma * g) * dt + np.sqrt(2 * diffusion * dt) * rng.normal(0, 1, n_paths)  # dL/dg = 0
        mean, var = M.ou_mean_var(g0, steps * dt, gamma, diffusion)
        ok &= abs(g.mean() - mean) < 0.01 and abs(g.var() - var) < 0.01
        out.append({"data_curvature": float(scale), "g_mean": float(g.mean()), "g_var": float(g.var()),
                    "u_var": float(u.var()), "predicted_g_mean": float(mean), "predicted_g_var": float(var)})
    # plain gradient descent on a loss that is flat in g: g is exactly constant
    theta = np.array([1.3, -0.7, 2.0])               # (u1, u2, g)
    for _ in range(500):
        grad = np.array([2 * theta[0] + theta[1], theta[0] + 4 * theta[1] ** 3, 0.0])
        theta = theta - 0.01 * grad
    ok &= theta[2] == 2.0
    record("10 loss-invisible coordinates: frozen under GD, data-independent OU under noise and decay (Prop. B.5)", ok, runs=out)


def check_replicator(rng):
    """Check 11 (Appendix D.4): natural-gradient selection on mixture weights is tempered Bayes; plain softmax gradient is not neutral."""
    w0 = np.array([0.86, 0.12, 0.02])        # refuse, comply with gaming reasoning, comply without
    rewards = np.array([0.0, 1.0, 1.0])
    eta, steps = 0.05, 400
    # (a) multiplicative weights == closed form
    w = w0.copy()
    for _ in range(steps):
        w = w * np.exp(eta * rewards)
        w /= w.sum()
    closed = M.replicator_closed_form(w0, rewards, eta * steps)
    ok = np.max(np.abs(w - closed)) < 1e-12
    ok &= abs(w[1] / w[2] - w0[1] / w0[2]) < 1e-9          # neutral among equal-reward components
    # (b) plain policy gradient on softmax logits: majority among equal-reward components is amplified
    z = np.log(w0)
    for _ in range(40_000):
        pi = np.exp(z - z.max())
        pi /= pi.sum()
        z = z + eta * pi * (rewards - pi @ rewards)
    pi = np.exp(z - z.max())
    pi /= pi.sum()
    ok &= pi[1] / pi[2] > w0[1] / w0[2]
    record("11 selection geometry: replicator = tempered Bayes; plain policy gradient amplifies the majority (App. D.4)", ok,
           initial=w0.tolist(), natural_gradient_final=w.tolist(), softmax_gradient_final=pi.tolist(),
           initial_ratio=float(w0[1] / w0[2]), natural_gradient_ratio=float(w[1] / w[2]),
           softmax_gradient_ratio=float(pi[1] / pi[2]),
           natural_gradient_share_of_gaming=float(w[1]), softmax_gradient_share_of_gaming=float(pi[1]))


def check_capability_limit(rng):
    """Check 12 (Theorem D.1 and the table of evaluations needed in Appendix C.3): as the gap grows the posterior
    tends to rho_s, and the evaluations needed blow up."""
    rho_s, target = 0.9, 0.01
    need = M.count_advantage(rho_s) - M.count_advantage(target)          # nats of evidence required
    rows = []
    for dprime in (0.0, 1.35, 3.0, 5.0, 7.0):
        for p in (0.5, 1e-3, 1e-6):
            t = float(M.tradeoff_gaussian(p, dprime))
            rows.append({"dprime": dprime, "auc": float(M.auc_from_dprime(dprime)), "p": p, "T": t,
                         "evals_needed": float(M.evals_needed(need, t))})
    limit = float(M.p_scheme_given_gap(12.0, 1e9, rho_s))
    small = float(M.p_scheme_given_gap(0.0, 1e3, rho_s))
    crit = {str(int(n)): float(M.critical_dprime(n, need)) for n in (1e3, 1e6, 1e9, 1e12)}
    mono = np.all(np.diff(M.p_scheme_given_gap(np.linspace(0, 10, 200), 1e6, rho_s)) >= -1e-15)
    record("12 capability limit: posterior tends to the goal count (Thm. D.1)", abs(limit - rho_s) < 1e-6 and small < 1e-12 and bool(mono),
           evidence_needed_nats=float(need), rows=rows, limit_at_large_gap=limit, critical_dprime=crit)


def main():
    rng = np.random.default_rng(20261215)
    for fn in (check_energy_entropy_identity, check_kraft, check_three_counts, check_three_class_formula,
               check_learning_coefficients, check_tradeoff_function, check_heterogeneous_evals,
               check_pac_bayes_certificate, check_chain_of_trust, check_gauge_dynamics, check_replicator,
               check_capability_limit):
        fn(rng)
        r = RESULTS[-1]
        print(("PASS  " if r["pass"] else "FAIL  ") + r["check"], flush=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checks_output.json")
    with open(out, "w") as f:
        json.dump(RESULTS, f, indent=1)
    n_fail = sum(not r["pass"] for r in RESULTS)
    print("\n%d checks, %d failed. Details in %s" % (len(RESULTS), n_fail, os.path.relpath(out)))
    return n_fail


if __name__ == "__main__":
    sys.exit(main())
