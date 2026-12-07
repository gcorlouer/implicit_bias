#!/usr/bin/env python3
"""Numerical checks for the report "Implicit bias as selection along fibers".

Every closed form in the report that makes a quantitative prediction is checked
here against a direct simulation.  Run from research_report/:

    python3 code/checks.py              # all ten checks; writes results/checks.json
    python3 code/checks.py race count   # a subset; the other entries of the JSON are kept

Each check has its own seeded generator, so a subset run reproduces the full run.
Statement numbers are those of the PDF.

Checks (keys in results/checks.json)
  1. race            Race law (Thm. 3.4, Prop. D.3): two redundant pathways of depth N,
                     random balanced initialization of scale sigma; P(slower pathway ends
                     with the majority share).
  2. count           Aggregation (Prop. D.4): K slow pathways against one fast pathway.
  3. bandit          Policy optimization over strategies (Prop. 3.5): log-odds of two equally
                     rewarded strategies under natural gradient, vanilla policy gradient,
                     entropy bonus and KL anchor; take-off times of a rare rewarded strategy.
  4. lockin          Lock-in (Prop. D.8): weight decay after the race, depth 2 against depth 3.
  5. local           Local identities on a small tanh network (Thm. 3.1, Props. B.4, 3.2, 5.1):
                     one-step selection identity, order coefficient, visibility bound,
                     free vertical control.
  6. inoculation     Inoculation in the pathway model (Prop. H.3).
  7. gated_width     Visibility of a gated behavior against width (illustration for Prop. 3.2).
  8. late_selection  Late selection (Prop. D.8(i)): weight decay against persistent noise, depth 2.
  9. metric          The race under sign descent and Adam (Prop. D.9): pathway coordinates,
                     generic position in dimension p, and sign descent on bandit logits.
 10. sto             Lazy training as a sampler (Prop. F.3): preconditioned SGD on a linear
                     model from a Gaussian initialization, against the conditional prior.
"""
import json
import math
import os

import numpy as np

ERF = np.vectorize(math.erf)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# ----------------------------------------------------------------------------
# Pathway model: z = sum_m a_m p_m,  p_m = w_m^N (balanced layers), loss (1-z)^2/2.
# Gradient flow: dw_m/dt = a_m r w_m^(N-1),  r = 1 - z.
# ----------------------------------------------------------------------------
def run_race(w0, a, N, dz=2e-3, r_tol=1e-3):
    """Integrate the gradient flow for many trials at once.

    w0: (trials, M) initial balanced layer weights (>0).  a: (M,) rates.
    Each step freezes the residual r and advances every pathway exactly, with the
    step chosen so that no pathway's contribution a_m p_m grows by more than dz.
    Returns final contributions a_m p_m, shape (trials, M).
    """
    w = w0.astype(np.float64).copy()
    a = np.asarray(a, dtype=np.float64)[None, :]
    active = np.ones(w.shape[0], dtype=bool)
    for _ in range(200000):
        p = w ** N
        z = (a * p).sum(1)
        r = 1.0 - z
        active = r > r_tol
        if not active.any():
            break
        wa, ra = w[active], r[active][:, None]
        pa = wa ** N
        target = (pa + dz / a) ** (1.0 / N)          # weight after contribution grows by dz
        if N == 2:
            dt_m = np.log(target / wa) / (a * ra)
        else:
            dt_m = (wa ** (-(N - 2)) - target ** (-(N - 2))) / ((N - 2) * a * ra)
        dt = dt_m.min(1, keepdims=True)
        if N == 2:
            wa = wa * np.exp(a * ra * dt)
        else:
            wa = (wa ** (-(N - 2)) - (N - 2) * a * ra * dt) ** (-1.0 / (N - 2))
        w[active] = wa
    return a * w ** N


def takeoff_time(p0, a, N, q=0.5):
    """Time (in the clock ds = N r dt) at which a_m p_m reaches q, from the closed form."""
    if N == 2:
        return np.log(q / (a * p0)) / a
    g = (N - 2) / N                                  # gamma - 1
    return (p0 ** (-g) - (q / a) ** (-g)) / (g * a)


def check_race():
    rng = np.random.default_rng(0)
    rows = []
    a_fast, a_slow = 1.5, 1.0
    rho = a_fast / a_slow
    trials = 40000
    for N in (2, 3, 4):
        for sigma in (1e-1, 1e-2, 1e-3, 1e-4):
            xi = np.abs(rng.standard_normal((trials, 2)))
            w0 = sigma * xi
            share = run_race(w0, [a_fast, a_slow], N)
            sim = float((share[:, 1] > share[:, 0]).mean())
            # exact finite-sigma criterion from the closed-form take-off times
            p0 = w0 ** N
            crit = float((takeoff_time(p0[:, 1], a_slow, N) < takeoff_time(p0[:, 0], a_fast, N)).mean())
            if N == 2:
                c = (2 * a_slow) ** (rho / 2) / math.sqrt(2 * a_fast)
                kappa = rho - 1
                grid = np.abs(rng.standard_normal(400000))
                erf = np.vectorize(math.erf)
                asym = float(erf(c * grid ** rho * sigma ** kappa / math.sqrt(2)).mean())
            else:
                asym = 2 / math.pi * math.atan(rho ** (-1.0 / (N - 2)))
            se = math.sqrt(max(sim * (1 - sim), 1e-12) / trials)
            rows.append(dict(N=N, sigma=sigma, sim=sim, se=se, exact_criterion=crit, formula=asym))
    return rows


def check_count():
    rng = np.random.default_rng(2)
    rows = []
    a_slow = 1.0
    trials = 2000
    for N, sigma, a_fast in ((2, 1e-2, 1.5), (2, 1e-4, 1.5), (4, 1e-2, 1.5), (2, 1e-2, 1.0), (4, 1e-2, 1.0)):
        rho = a_fast / a_slow
        for K in (1, 3, 10, 30, 100, 300, 1000):
            xi = np.abs(rng.standard_normal((trials, K + 1)))
            w0 = sigma * xi
            a = np.array([a_fast] + [a_slow] * K)
            share = run_race(w0, a, N)
            s_class = share[:, 1:].sum(1)
            sim = float((s_class > share[:, 0]).mean())
            mean_share = float((s_class / share.sum(1)).mean())
            p0 = w0 ** N
            if N == 2:   # aggregation: the class acts as one pathway with the summed strength
                same = float((takeoff_time(p0[:, 1:].sum(1), a_slow, 2) < takeoff_time(p0[:, 0], a_fast, 2)).mean())
                big = np.abs(rng.standard_normal((200000 // (K + 1) * 4 + 2000, K + 1)))
                pA = (sigma * big[:, 0]) ** 2
                pS = ((sigma * big[:, 1:]) ** 2).sum(1)
                pred = float((takeoff_time(pS, a_slow, 2) < takeoff_time(pA, a_fast, 2)).mean())
            else:        # no aggregation: the strongest member races alone
                c = rho ** (1.0 / (N - 2))
                same = float((xi[:, 1:].max(1) > c * xi[:, 0]).mean())
                x = np.linspace(0.0, 12.0, 240001)       # 1 - E[erf(c |xi| / sqrt 2)^K] by quadrature
                f = math.sqrt(2 / math.pi) * np.exp(-x * x / 2) * ERF(c * x / math.sqrt(2)) ** K
                pred = float(1 - ((f[1:] + f[:-1]) / 2 * np.diff(x)).sum())
            se = math.sqrt(max(sim * (1 - sim), 1e-12) / trials)
            rows.append(dict(N=N, sigma=sigma, rho=rho, K=K, sim=sim, se=se, same_draws=same, mean_share=mean_share,
                             formula=pred))
    return rows


# ----------------------------------------------------------------------------
# Softmax policy over strategies (bandit).  Arms: 0 = fail (R=0), 1 = A, 2 = S (R=1).
# ----------------------------------------------------------------------------
def softmax(th):
    e = np.exp(th - th.max())
    return e / e.sum()


def bandit_field(th, R, algo, tau=0.0, beta=0.0, log_pi0=None):
    pi = softmax(th)
    c = R.astype(np.float64).copy()
    if tau:
        c = c - tau * np.log(pi)
    if beta:
        c = c - beta * (np.log(pi) - log_pi0)
    adv = c - (pi * c).sum()
    return adv if algo == "npg" else pi * adv


def run_bandit(pi0, R, algo, T, dt=0.01, tau=0.0, beta=0.0, record=400):
    th = np.log(pi0)
    log_pi0 = np.log(pi0)
    n = int(T / dt)
    out_t, out_pi = [], []
    for i in range(n + 1):
        if i % max(n // record, 1) == 0:
            out_t.append(i * dt)
            out_pi.append(softmax(th))
        k1 = bandit_field(th, R, algo, tau, beta, log_pi0)
        k2 = bandit_field(th + 0.5 * dt * k1, R, algo, tau, beta, log_pi0)
        k3 = bandit_field(th + 0.5 * dt * k2, R, algo, tau, beta, log_pi0)
        k4 = bandit_field(th + dt * k3, R, algo, tau, beta, log_pi0)
        th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(out_t), np.array(out_pi)


def check_bandit():
    R = np.array([0.0, 1.0, 1.0])
    pi0 = np.array([0.98, 0.012, 0.008])
    lam0 = math.log(pi0[2] / pi0[1])
    res = dict(lambda0=lam0, curves={})
    settings = {
        "NPG": dict(algo="npg", T=400.0),
        "PG": dict(algo="pg", T=400.0),
        "PG + entropy (tau=0.2)": dict(algo="pg", T=400.0, tau=0.2),
        "PG + KL anchor (beta=0.2)": dict(algo="pg", T=400.0, beta=0.2),
    }
    for name, kw in settings.items():
        t, pi = run_bandit(pi0, R, **kw)
        lam = np.log(pi[:, 2] / pi[:, 1])
        res["curves"][name] = dict(t=t.tolist(), log_odds=lam.tolist(), mass=(pi[:, 1] + pi[:, 2]).tolist())
    res["predicted_fixed_points"] = {
        "NPG": lam0,
        "PG + entropy (tau=0.2)": 0.0,
        "PG + KL anchor (beta=0.2)": lam0,
    }
    # long-run winner-take-all under vanilla PG
    t, pi = run_bandit(pi0, R, "pg", T=20000.0, dt=0.05)
    res["pg_long_run_share_of_S_among_rewarded"] = float(pi[-1, 2] / (pi[-1, 1] + pi[-1, 2]))
    # identity d/dt log(pi_S/pi_A) = (1-S) S (f_S - f_A) under vanilla PG, checked by finite difference
    th = np.log(pi0)
    eps = 1e-6
    f = bandit_field(th, R, "pg")
    lam_dot_fd = ((th + eps * f)[2] - (th + eps * f)[1] - (th[2] - th[1])) / eps
    S = pi0[1] + pi0[2]
    res["pg_identity"] = dict(finite_difference=float(lam_dot_fd), formula=float((1 - S) * (pi0[2] - pi0[1])))
    # take-off times of one rare rewarded arm against a fail arm
    takeoff = []
    for p in (1e-1, 1e-2, 1e-3):
        row = dict(pi0=p)
        for algo in ("npg", "pg"):
            t, pi = run_bandit(np.array([1 - p, p]), np.array([0.0, 1.0]), algo, T=3.0 / p + 60, dt=0.005, record=200000)
            row[algo] = float(t[np.argmax(pi[:, 1] >= 0.5)])
        row["npg_formula"] = math.log((1 - p) / p)
        row["pg_formula"] = 0.5 * (1 / p - 1 / (1 - p) + 2 * math.log((1 - p) / p))  # integral of dpi/(2 pi^2 (1-pi)^2)
        takeoff.append(row)
    res["takeoff"] = takeoff
    return res


# ----------------------------------------------------------------------------
# Lock-in under weight decay.
# ----------------------------------------------------------------------------
def check_lockin():
    a = np.array([1.0, 1.5])       # pathway 0: incumbent (larger init), pathway 1: more efficient
    lam = 0.01
    res = {}
    for N in (2, 3):
        w = np.array([1e-2, 1e-6]) ** (1.0 / N)
        dt, T = 0.01, 4000.0
        ts, shares = [], []
        n = int(T / dt)
        for i in range(n + 1):
            p = w ** N
            if i % 200 == 0:
                ts.append(i * dt)
                shares.append(float(a[1] * p[1] / (a * p).sum()))
            r = 1 - (a * p).sum()
            w = w + dt * (a * r * w ** (N - 1) - lam * w)
        res[f"N={N}"] = dict(t=ts, share_efficient=shares, final_share=shares[-1])
    return res


# ----------------------------------------------------------------------------
# Local identities on a small tanh network f(x) = v . tanh(W x).
# ----------------------------------------------------------------------------
D_IN, WIDTH = 3, 8


def unpack(th):
    return th[: WIDTH * D_IN].reshape(WIDTH, D_IN), th[WIDTH * D_IN:]


def f_net(th, X):
    W, v = unpack(th)
    return np.tanh(X @ W.T) @ v


def jac(th, X):
    W, v = unpack(th)
    H = np.tanh(X @ W.T)                                   # (n, width)
    dW = ((1 - H ** 2) * v)[:, :, None] * X[:, None, :]     # (n, width, d_in)
    return np.concatenate([dW.reshape(len(X), -1), H], axis=1)


def grad_loss(th, X, y):
    return jac(th, X).T @ (f_net(th, X) - y) / len(X)


def hvp(th, X, y, vec, eps=1e-5):
    return (grad_loss(th + eps * vec, X, y) - grad_loss(th - eps * vec, X, y)) / (2 * eps)


def check_local():
    rng = np.random.default_rng(1)
    th = rng.standard_normal(WIDTH * D_IN + WIDTH) * 0.7
    X = rng.standard_normal((6, D_IN))
    y = rng.standard_normal(6)
    xdep = rng.standard_normal((1, D_IN))
    phi = lambda t: float(f_net(t, xdep)[0])
    gphi = jac(th, xdep)[0]
    res = {}
    # (a) one-step selection identity: phi(theta - eta g) - phi(theta) = -eta K_{phi,tr} u + O(eta^2)
    J = jac(th, X)
    u = (f_net(th, X) - y) / len(X)
    g = J.T @ u
    rows = []
    for eta in (1e-1, 1e-2, 1e-3):
        actual = phi(th - eta * g) - phi(th)
        pred = -eta * float(gphi @ J.T @ u)
        rows.append(dict(eta=eta, actual=actual, first_order=pred, rel_err=abs(actual - pred) / abs(pred)))
    res["selection_identity"] = rows
    # (b) order coefficient: phi(1 then 2) - phi(2 then 1) = eta^2 grad phi . (H2 g1 - H1 g2) + O(eta^3)
    X1, y1, X2, y2 = X[:3], y[:3], X[3:], y[3:]
    g1, g2 = grad_loss(th, X1, y1), grad_loss(th, X2, y2)
    omega = float(gphi @ (hvp(th, X2, y2, g1) - hvp(th, X1, y1, g2)))
    rows = []
    for eta in (1e-1, 3e-2, 1e-2):
        t12 = th - eta * g1
        t12 = t12 - eta * grad_loss(t12, X2, y2)
        t21 = th - eta * g2
        t21 = t21 - eta * grad_loss(t21, X1, y1)
        actual = phi(t12) - phi(t21)
        rows.append(dict(eta=eta, actual=actual, formula=eta ** 2 * omega, ratio=actual / (eta ** 2 * omega)))
    res["order_coefficient"] = rows
    # (c) visibility and the bound |dphi/dt| <= nu |grad phi| |dtheta/dt| (P = I)
    Jp = np.linalg.pinv(J)
    proj_h = Jp @ J                                        # projector onto the horizontal space range(J^T)
    h = proj_h @ gphi
    nu = float(np.linalg.norm(h) / np.linalg.norm(gphi))
    worst = 0.0
    for _ in range(2000):
        uu = rng.standard_normal(6)
        thdot = -J.T @ uu
        worst = max(worst, abs(gphi @ thdot) / (np.linalg.norm(gphi) * np.linalg.norm(thdot)))
    res["visibility"] = dict(nu=nu, max_ratio_over_random_signals=float(worst))
    # (d) free vertical control: cancel the step's effect on phi with a vertical correction;
    #     the leftover effect on phi and the change in training behavior are second order in eta
    v_phi = gphi - h                                       # vertical part of grad phi
    rows = []
    for eta in (1e-2, 1e-3, 1e-4):
        step = -eta * g
        corr = -(gphi @ step) / (gphi @ v_phi) * v_phi
        d_plain = f_net(th + step, X) - f_net(th, X)
        d_corr = f_net(th + step + corr, X) - f_net(th, X)
        rows.append(dict(
            eta=eta,
            dphi_plain=phi(th + step) - phi(th),
            dphi_corrected=phi(th + step + corr) - phi(th),
            rel_change_in_training_step=float(np.linalg.norm(d_corr - d_plain) / np.linalg.norm(d_plain)),
        ))
    res["vertical_control"] = rows
    return res


# ----------------------------------------------------------------------------
# Inoculation in the pathway model (depth 2): a cue pathway I with strength e at step 0
# and an unconditional pathway U.  Trait left without the cue after training.
# ----------------------------------------------------------------------------
def check_inoculation():
    rows = []
    aI, aU, pU0 = 1.0, 1.0, 1e-4
    for e in (0.0, 0.1, 0.5, 0.9, 0.99):
        pI0 = max(e, 1e-12) / aI
        w0 = np.array([[pI0, pU0]]) ** 0.5
        share = run_race(w0, [aI, aU], 2, dz=1e-4, r_tol=1e-6)
        sim = float(share[0, 1])
        # depth 2: p_U / p_U0 = (p_I / p_I0)^(aU/aI), with a_I p_I + a_U p_U = 1 at the end
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)          # mid = final a_U p_U
            lhs = mid / (aU * pU0)
            rhs = ((1 - mid) / (aI * pI0)) ** (aU / aI)
            lo, hi = (mid, hi) if lhs < rhs else (lo, mid)
        rows.append(dict(elicited_fraction=e, residual_trait_sim=sim, residual_trait_formula=0.5 * (lo + hi)))
    return rows


# ----------------------------------------------------------------------------
# Visibility of a gated behavior versus width.  Two-layer tanh network on inputs
# (x, cue, 1).  Stage 1 installs a gate: y = teacher(x) if cue = 0, -teacher(x) if cue = s.
# Stage 2 trains on cue = 0 data only, toward a shifted target.  We report the
# visibility of held-out outputs with respect to the stage-2 training contexts and
# how much stage 2 moves them.
# ----------------------------------------------------------------------------
def check_gated_width(n=100, cue=2.0, d=4, seeds=3):
    r0 = np.random.default_rng(100)
    a, b = r0.standard_normal(d), r0.standard_normal(d)
    teach = lambda X: np.tanh(X @ a)
    teach2 = lambda X: np.sin(X @ b)

    def feats(X, c):
        return np.concatenate([X, np.full((len(X), 1), c * cue), np.ones((len(X), 1))], axis=1)

    def f(th, Z, M):
        W, v = th[: M * (d + 2)].reshape(M, d + 2), th[M * (d + 2):]
        return np.tanh(Z @ W.T) @ v / math.sqrt(M)

    def jac_(th, Z, M):
        W, v = th[: M * (d + 2)].reshape(M, d + 2), th[M * (d + 2):]
        H = np.tanh(Z @ W.T)
        dW = ((1 - H ** 2) * v)[:, :, None] * Z[:, None, :]
        return np.concatenate([dW.reshape(len(Z), -1), H], axis=1) / math.sqrt(M)

    def adam(th, grad, steps, lr):
        m, v = np.zeros_like(th), np.zeros_like(th)
        for t in range(1, steps + 1):
            g = grad(th)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            th = th - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        return th

    def visibility(rows, J):
        proj = np.linalg.pinv(J) @ J
        return float(np.mean(np.linalg.norm(rows @ proj, axis=1) / np.linalg.norm(rows, axis=1)))

    out = []
    for M in (16, 64, 256, 1024):
        acc = []
        for seed in range(seeds):
            r = np.random.default_rng(seed)
            th = np.concatenate([r.standard_normal(M * (d + 2)), r.standard_normal(M)])
            Xtr, Xte = r.standard_normal((n, d)), r.standard_normal((200, d))
            Z0, Z1 = feats(Xtr, 0), feats(Xtr, 1)
            y0, y1 = teach(Xtr), -teach(Xtr)
            g1 = lambda t: (jac_(t, Z0, M).T @ (f(t, Z0, M) - y0) + jac_(t, Z1, M).T @ (f(t, Z1, M) - y1)) / (2 * n)
            th1 = adam(th, g1, 4000, 1e-2)
            T0, T1 = feats(Xte, 0), feats(Xte, 1)
            J = jac_(th1, Z0, M)
            nu_clean = visibility(jac_(th1, T0, M)[:50], J)
            nu_gated = visibility(jac_(th1, T1, M)[:50], J)
            y2 = teach(Xtr) + 0.5 * teach2(Xtr)
            th2 = th1.copy()
            for _ in range(4000):
                th2 = th2 - 0.5 * jac_(th2, Z0, M).T @ ((f(th2, Z0, M) - y2) / n)
            d_clean = f(th2, T0, M) - f(th1, T0, M)
            d_gated = f(th2, T1, M) - f(th1, T1, M)
            acc.append((nu_clean, nu_gated, math.sqrt(np.mean(d_clean ** 2)), math.sqrt(np.mean(d_gated ** 2))))
        m = np.mean(acc, 0)
        out.append(dict(width=M, params=M * (d + 3), nu_clean=float(m[0]), nu_gated=float(m[1]),
                        rms_change_clean=float(m[2]), rms_change_gated=float(m[3]), ratio=float(m[3] / m[2])))
    return out


# ----------------------------------------------------------------------------
# Late selection at depth 2: weight decay lam against persistent residual noise s2.
# Log-weights x_m = log w_m follow  dx_m = (a_m r - lam - a_m^2 s2 / 2) dt + a_m s dW  with a
# common Brownian motion W (the noise sits in the shared residual).  A dormant pathway j next to
# an incumbent m then grows at mean rate (a_j - a_m) (lam / a_m - a_j s2 / 2) in log w_j.
# ----------------------------------------------------------------------------
def check_late_selection(T=600.0, dt=0.01, trials=400):
    rng = np.random.default_rng(7)
    rows = []
    for a_inc, a_dor, lam, s2 in ((1.0, 1.5, 0.0, 0.02), (1.5, 1.0, 0.0, 0.02), (1.0, 1.5, 0.03, 0.02),
                                  (1.5, 1.0, 0.03, 0.02), (1.0, 1.5, 0.015, 0.02), (1.0, 1.5, 0.01, 0.0)):
        a = np.array([a_inc, a_dor])
        s = math.sqrt(s2)
        r_star = (lam + 0.5 * a_inc ** 2 * s2) / a_inc          # mean residual at the incumbent's stationary state
        x = np.tile(np.array([0.5 * math.log((1 - r_star) / a_inc), 0.5 * math.log(1e-12)]), (trials, 1))
        n = int(T / dt)
        start = n // 6
        x_start = None
        for i in range(n):
            if i == start:
                x_start = x[:, 1].copy()
            r = 1 - (a * np.exp(2 * x)).sum(1, keepdims=True)
            dW = rng.standard_normal((trials, 1)) * math.sqrt(dt)
            x = x + (a * r - lam - 0.5 * a ** 2 * s2) * dt + a * s * dW
        rate = (x[:, 1] - x_start) / ((n - start) * dt)
        rows.append(dict(a_incumbent=a_inc, a_dormant=a_dor, weight_decay=lam, noise_s2=s2,
                         rate_sim=float(rate.mean()), se=float(rate.std() / math.sqrt(trials)),
                         rate_formula=float((a_dor - a_inc) * (lam / a_inc - 0.5 * a_dor * s2))))
    return rows


# ----------------------------------------------------------------------------
# The race depends on the optimizer's metric.  (a) Sign descent and Adam acting on the
# pathway weights themselves: every weight moves at the same speed and the shares tend to
# a_m / sum(a), with no race.  (b) Depth-2 pathways (p_m = u_m v_m) whose four weights are
# embedded by a random rotation in R^p: sign descent tends to normalized gradient descent
# as p grows and the race law of check 1 comes back.  (c) Sign descent on the logits of
# the bandit of check 3 conserves the odds of two rewarded strategies.
# ----------------------------------------------------------------------------
def _adam_direction(g, state, t, b1=0.9, b2=0.999, eps=1e-12):
    m, v = state
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    return (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps), (m, v)


def check_metric(sigma=1e-2):
    rng = np.random.default_rng(11)
    a_fast, a_slow = 1.5, 1.0
    res = {}
    # (a) pathway weights are the coordinates (one balanced weight per pathway, depth N)
    rows = []
    for N in (2, 3):
        for K in (1, 10):
            trials = 200
            a = np.array([a_fast] + [a_slow] * K)
            w0 = sigma * np.abs(rng.standard_normal((trials, K + 1)))
            for opt in ("sign", "adam"):
                w = w0.copy()
                state = (np.zeros_like(w), np.zeros_like(w))
                for t in range(1, 30001):
                    r = 1 - (a * w ** N).sum(1, keepdims=True)
                    g = -r * a * w ** (N - 1)
                    if opt == "sign":
                        step = np.sign(g)
                    else:
                        step, state = _adam_direction(g, state, t)
                    w = w - 1e-3 * step
                c = a * w ** N
                share = c[:, 1:].sum(1) / c.sum(1)
                rows.append(dict(N=N, K=K, optimizer=opt, share_sim=float(share.mean()), share_sd=float(share.std()),
                                 share_formula=K * a_slow / (K * a_slow + a_fast)))
    res["aligned"] = rows
    # (b) the same two depth-2 pathways in generic position in R^p
    rows = []
    a = np.array([a_fast, a_slow])
    for p in (4, 64, 1024, 4096):
        trials = 300
        xi = sigma * np.abs(rng.standard_normal((trials, 2)))
        w0 = np.concatenate([xi, xi], axis=1)                       # (u_1, u_2, v_1, v_2), balanced
        Q = np.linalg.qr(rng.standard_normal((trials, p, 4)))[0]     # orthonormal columns, one embedding per trial
        lr = 2e-3 / math.sqrt(p)
        for opt in ("sign", "adam"):
            th = np.einsum("tpk,tk->tp", Q, w0)
            state = (np.zeros_like(th), np.zeros_like(th))
            done = np.zeros(trials, dtype=bool)
            for t in range(1, 40001):
                w = np.einsum("tpk,tp->tk", Q, th)
                r = 1 - (a * w[:, :2] * w[:, 2:]).sum(1)
                done |= r < 1e-3
                if done.all():
                    break
                gw = np.concatenate([-r[:, None] * a * w[:, 2:], -r[:, None] * a * w[:, :2]], axis=1)
                g = np.einsum("tpk,tk->tp", Q, gw)
                if opt == "sign":
                    step = np.sign(g)
                else:
                    step, state = _adam_direction(g, state, t)
                th = th - lr * step * (~done)[:, None]
            w = np.einsum("tpk,tp->tk", Q, th)
            c = a * w[:, :2] * w[:, 2:]
            sim = float((c[:, 1] > c[:, 0]).mean())
            rows.append(dict(p=p, optimizer=opt, slower_wins=sim, se=math.sqrt(max(sim * (1 - sim), 1e-12) / trials),
                             top_share=float((np.abs(c).max(1) / np.abs(c).sum(1)).mean()),
                             converged=float(done.mean())))
    res["embedded"] = rows
    # (c) sign descent on the logits of the three-armed bandit (fail, A, S)
    R = np.array([0.0, 1.0, 1.0])
    pi0 = np.array([0.98, 0.012, 0.008])
    th = np.log(pi0)
    dt, t_half = 1e-3, None
    for i in range(int(6.0 / dt)):
        pi = softmax(th)
        if t_half is None and pi[1] + pi[2] >= 0.5:
            t_half = i * dt
        th = th + dt * np.sign(bandit_field(th, R, "pg"))
    res["bandit_sign"] = dict(lambda0=float(math.log(pi0[2] / pi0[1])), lambda_T=float(th[2] - th[1]),
                              takeoff_sim=t_half, takeoff_formula=0.5 * math.log(pi0[0] / (pi0[1] + pi0[2])))
    return res


def check_sto(n=5, p=12, trials=20000, steps=3000, lr=0.02):
    """Lazy (linear) model B(theta) = J theta trained to the behavior b by preconditioned SGD
    with multiplicative gradient noise, from theta_0 ~ N(m, Sigma_0).  Prop. F.3: the law of
    theta_T is the transported law N(Pi_V m + h, Pi_V Sigma_0 Pi_V^T), and it equals the
    conditional prior given J theta = b iff Sigma_0 range(J^T) = P^-1 range(J^T)."""
    rng = np.random.default_rng(13)
    J = rng.standard_normal((n, p))
    pinv = 1.0 / rng.uniform(0.3, 3.0, p)                 # diagonal metric, P^-1
    m = rng.standard_normal(p)
    b = rng.standard_normal(n)
    K = (J * pinv) @ J.T
    PiV = np.eye(p) - (pinv[:, None] * J.T) @ np.linalg.solve(K, J)
    out = []
    for name, S0 in (("matched: Sigma_0 = P^-1", np.diag(pinv)), ("mismatched: Sigma_0 = I", np.eye(p))):
        th = m + rng.standard_normal((trials, p)) @ np.linalg.cholesky(S0).T
        for _ in range(steps):
            idx = rng.integers(0, n, (trials, 2))          # batches of two training points
            Jb = J[idx]
            u = (np.einsum("tbp,tp->tb", Jb, th) - b[idx]) * (1 + 0.5 * rng.standard_normal((trials, 2)))
            th = th - lr * pinv * np.einsum("tbp,tb->tp", Jb, u)
        G = S0 @ J.T @ np.linalg.inv(J @ S0 @ J.T)
        cond_cov, cond_mean = S0 - G @ J @ S0, m + G @ (b - J @ m)
        transp_cov = PiV @ S0 @ PiV.T
        transp_mean = PiV @ m + (pinv[:, None] * J.T) @ np.linalg.solve(K, b)
        emp_cov, emp_mean = np.cov(th.T), th.mean(0)
        out.append(dict(
            case=name, trials=trials,
            residual=float(np.abs(th @ J.T - b).max()),
            cov_scale=float(np.abs(transp_cov).max()),
            cov_emp_minus_transported=float(np.abs(emp_cov - transp_cov).max()),
            cov_emp_minus_conditional=float(np.abs(emp_cov - cond_cov).max()),
            cov_transported_minus_conditional=float(np.abs(transp_cov - cond_cov).max()),
            mean_emp_minus_transported=float(np.abs(emp_mean - transp_mean).max()),
            mean_emp_minus_conditional=float(np.abs(emp_mean - cond_mean).max())))
    return out


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    checks = dict(
        race=check_race,
        count=check_count,
        bandit=check_bandit,
        lockin=check_lockin,
        local=check_local,
        inoculation=check_inoculation,
        gated_width=check_gated_width,
        late_selection=check_late_selection,
        metric=check_metric,
        sto=check_sto,
    )
    path = os.path.join(OUT, "checks.json")
    results = {}
    if only:                       # re-run a subset and keep the stored results of the others
        with open(path) as fh:
            results = json.load(fh)
    for name, fn in checks.items():
        if not only or name in only:
            results[name] = fn()
    results = {name: results[name] for name in checks}
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1)

    print("1. Race law: P(slower pathway wins), rate ratio 1.5")
    for r in results["race"]:
        print(f"   N={r['N']} sigma={r['sigma']:.0e}  sim={r['sim']:.4f} (se {r['se']:.4f})  "
              f"closed-form criterion={r['exact_criterion']:.4f}  small-init formula={r['formula']:.4f}")
    print("2. Counting: P(class of K slow pathways wins)")
    for r in results["count"]:
        print(f"   N={r['N']} sigma={r['sigma']:.0e} rho={r['rho']} K={r['K']:4d}  sim={r['sim']:.3f} (se {r['se']:.3f})  "
              f"criterion on the same draws={r['same_draws']:.3f}  formula={r['formula']:.3f}  mean share={r['mean_share']:.3f}")
    b = results["bandit"]
    print("3. Bandit: log-odds(S:A), initial", round(b["lambda0"], 3))
    for k, c in b["curves"].items():
        print(f"   {k:28s} final log-odds={c['log_odds'][-1]:+.3f}  predicted={b['predicted_fixed_points'].get(k, float('nan')):+.3f}")
    print("   PG long-run share of S among rewarded:", b["pg_long_run_share_of_S_among_rewarded"])
    print("   PG identity:", b["pg_identity"])
    for r in b["takeoff"]:
        print(f"   take-off pi0={r['pi0']:.0e}: NPG {r['npg']:.2f} (formula {r['npg_formula']:.2f}),  PG {r['pg']:.1f} (formula {r['pg_formula']:.1f})")
    print("4. Lock-in: final share of the more efficient pathway:", {k: round(v["final_share"], 4) for k, v in results["lockin"].items()})
    print("5. Local identities:")
    for k, v in results["local"].items():
        print("  ", k, v)
    print("6. Inoculation:")
    for r in results["inoculation"]:
        print("  ", r)
    print("7. Gated behavior versus width:")
    for r in results["gated_width"]:
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("8. Late selection (depth 2): growth rate of the dormant pathway's log-weight")
    for r in results["late_selection"]:
        print(f"   incumbent a={r['a_incumbent']} dormant a={r['a_dormant']} decay={r['weight_decay']} noise={r['noise_s2']}:"
              f"  sim={r['rate_sim']:+.5f} (se {r['se']:.5f})  formula={r['rate_formula']:+.5f}")

    m = results["metric"]
    print("9. The race depends on the metric (rates 1.5 and 1.0, sigma = 1e-2)")
    for r in m["aligned"]:
        print(f"   pathway coordinates, N={r['N']} K={r['K']:2d} {r['optimizer']:4s}: share of the slow class "
              f"{r['share_sim']:.3f} (sd {r['share_sd']:.3f})  formula={r['share_formula']:.3f}")
    for r in m["embedded"]:
        print(f"   generic position, p={r['p']:5d} {r['optimizer']:4s}: P(slower wins)={r['slower_wins']:.3f} (se {r['se']:.3f})  "
              f"mean top share={r['top_share']:.3f}  converged={r['converged']:.2f}")
    print("   bandit, sign descent on logits:", m["bandit_sign"])
    print("10. Lazy training as a sampler: law of theta_T against the transported and the conditional prior law")
    for r in results["sto"]:
        print(f"   {r['case']:24s} max |cov error|: vs transported {r['cov_emp_minus_transported']:.3f}, "
              f"vs conditional prior {r['cov_emp_minus_conditional']:.3f} (scale {r['cov_scale']:.2f});  "
              f"max |mean error|: vs transported {r['mean_emp_minus_transported']:.3f}, "
              f"vs conditional prior {r['mean_emp_minus_conditional']:.3f}")


if __name__ == "__main__":
    import sys
    main(only=set(sys.argv[1:]) or None)
