"""Analysis 2: gradient descent as a dynamical system.

The learning problem: fit the post-2010 trend line of analysis 1,
    y = theta0 + theta1 * x,   x = years since 2010,   y = log10(training compute),
by minimising the mean squared error
    L(theta) = (1/n) * sum_i (y_i - theta0 - theta1 * x_i)^2.

Gradient flow (continuous-time learning):      d theta / ds = -grad L(theta)
For this loss, grad L(theta) = H (theta - theta*), with
    H = (2/n) X^T X          (Hessian, constant, symmetric, positive definite)
    theta* = least-squares solution (the bottom of the bowl)
so the gradient flow is the 2-D LINEAR system  e' = -H e,  e = theta - theta*.
    equilibrium   e = 0 (theta = theta*)
    eigenvalues   -lambda_1, -lambda_2 < 0   ->  stable node
    solution      e(s) = sum_i c_i exp(-lambda_i s) v_i

Gradient descent with learning rate eta is Euler's method for this ODE:
    e_{k+1} = (I - eta H) e_k,
which converges if and only if |1 - eta * lambda_i| < 1 for both i,
i.e. 0 < eta < 2 / lambda_max. The slow direction shrinks by (1 - eta * lambda_min)
per step, so a large ratio lambda_max / lambda_min (condition number) means slow learning.

Rescaling x to mean 0 and standard deviation 1 makes H = 2 I: both eigenvalues equal,
the bowl becomes round, and gradient descent converges in a few steps.

Run from the repo root:  python src/analysis_gradient.py
Outputs:
    results/gradient_dynamics.csv   eigenvalues, eigenvectors, max learning rate, per scaling
    results/learning_runs.csv       steps to converge for each learning-rate experiment
    figures/fig2_phase_portraits.pdf
    figures/fig3_learning_curves.pdf
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

from common import AQUA, BLUE, GRID, INK, INK2, ORANGE, ROOT, load_models, save

LANDSCAPE = LinearSegmentedColormap.from_list("landscape", ["#f4f8fd", "#b9d3f2", "#5f93d4"])

BREAK = 2010
TOL = 0.01          # "reached the goal" = distance to the best fit below 1% of the starting distance
MAX_STEPS = 20000


class Problem:
    """Least-squares line fit y = theta0 + theta1 * x with mean squared error loss."""

    def __init__(self, x, y):
        self.X = np.c_[np.ones(len(x)), x]
        self.y = y
        self.n = len(y)
        self.H = 2 / self.n * self.X.T @ self.X
        self.theta_star = np.linalg.lstsq(self.X, y, rcond=None)[0]
        self.lam, self.V = np.linalg.eigh(self.H)        # ascending: lam[0] = slow
        self.loss_star = self.loss(self.theta_star)

    def loss(self, theta):
        r = self.y - self.X @ theta
        return float(r @ r / self.n)

    def grad(self, theta):
        return -2 / self.n * self.X.T @ (self.y - self.X @ theta)

    def flow(self, theta0, s):
        """Exact gradient-flow solution theta(s) for times s (array)."""
        e0 = self.V.T @ (np.asarray(theta0) - self.theta_star)
        e = (self.V * 1.0) @ (np.exp(-np.outer(self.lam, s)) * e0[:, None])
        return self.theta_star[:, None] + e

    def descend(self, theta0, eta, steps):
        """Gradient descent theta_{k+1} = theta_k - eta * grad L(theta_k)."""
        th = np.array(theta0, float)
        path, gaps = [th.copy()], [self.loss(th) - self.loss_star]
        for _ in range(steps):
            th = th - eta * self.grad(th)
            path.append(th.copy())
            gaps.append(self.loss(th) - self.loss_star)
            if not np.isfinite(gaps[-1]) or gaps[-1] > 1e12:
                break
        return np.array(path), np.array(gaps)


def distance_ratio(P, path):
    """Distance from the best fit, as a fraction of the starting distance."""
    dist = np.linalg.norm(path - P.theta_star, axis=1)
    return dist / dist[0]


def steps_to_goal(P, path):
    hit = np.nonzero(distance_ratio(P, path) <= TOL)[0]
    return int(hit[0]) if len(hit) else None


def landscape_panel(ax, P, xlim, ylim, path, title, xlabel, ylabel, path_note, note_xy):
    """Map of the loss (light = low error), sparse downhill arrows, the learning path, start and goal."""
    g0, g1 = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    th = np.stack([g0.ravel(), g1.ravel()])
    Lg = ((P.y[:, None] - P.X @ th) ** 2).mean(axis=0).reshape(g0.shape)
    levels = P.loss_star + (Lg.max() - P.loss_star) * np.linspace(0, 1, 14) ** 2
    ax.contourf(g0, g1, Lg, levels=levels, cmap=LANDSCAPE, zorder=0)
    ax.contour(g0, g1, Lg, levels=levels, colors="white", linewidths=0.5, alpha=0.7, zorder=1)

    # sparse arrows showing the downhill direction -grad L (all the same length)
    q0, q1 = np.meshgrid(np.linspace(*xlim, 9)[1:-1], np.linspace(*ylim, 7)[1:-1])
    G = P.H @ (np.stack([q0.ravel(), q1.ravel()]) - P.theta_star[:, None])
    sx, sy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    u, v = -G[0] / sx, -G[1] / sy
    n = np.hypot(u, v) + 1e-12
    ax.quiver(q0.ravel(), q1.ravel(), u / n * sx, v / n * sy, angles="xy", scale_units="xy",
              scale=1 / 0.055, color="#3d3c39", alpha=0.55, width=0.004, headwidth=4, headlength=4,
              pivot="mid", zorder=2)

    ax.plot(path[:, 0], path[:, 1], color=ORANGE, lw=1.4, zorder=3)
    ax.plot(path[:, 0], path[:, 1], "o", color=ORANGE, ms=2.6, zorder=3)
    ax.plot(*path[0], "o", ms=10, mfc="white", mec=INK, mew=1.8, zorder=5)
    ax.plot(*P.theta_star, "*", ms=18, color=INK, zorder=5)
    ax.annotate("start", path[0], xytext=(8, -14), textcoords="offset points", fontsize=9, fontweight="bold")
    ax.annotate("goal: best-fit line", P.theta_star, xytext=(10, -16), textcoords="offset points",
                fontsize=9, fontweight="bold")
    ax.text(*note_xy, path_note, fontsize=9, color=ORANGE, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2), zorder=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(False)


def main():
    d = load_models()
    post = d[d.t >= BREAK]
    x_raw = (post.t - BREAK).to_numpy()
    y = post.log_c.to_numpy()
    x_std = (x_raw - x_raw.mean()) / x_raw.std()

    raw, std = Problem(x_raw, y), Problem(x_std, y)
    eta_max_raw, eta_max_std = 2 / raw.lam[1], 2 / std.lam[1]

    # learning-rate experiments, all starting from the same line y = 0 (theta = 0)
    runs = [
        ("raw x, eta = 0.9 x max", raw, 0.9 * eta_max_raw),
        ("raw x, eta = 1.02 x max", raw, 1.02 * eta_max_raw),
        ("rescaled x, eta = 0.25", std, 0.25),
        ("rescaled x, eta = 0.5", std, 0.5),
    ]
    out = {}
    rows = []
    for name, P, eta in runs:
        path, gaps = P.descend([0.0, 0.0], eta, MAX_STEPS)
        out[name] = (path, gaps)
        factors = np.abs(1 - eta * P.lam)
        rows.append(dict(run=name, learning_rate=eta, max_stable_rate=2 / P.lam[1],
                         shrink_factor_slow=factors[0], shrink_factor_fast=factors[1],
                         converges=bool(factors.max() < 1),
                         steps_to_goal=steps_to_goal(P, path), steps_run=len(gaps) - 1))
    runs_df = pd.DataFrame(rows)

    dyn = pd.DataFrame([
        dict(scaling=name, n=P.n, theta0_star=P.theta_star[0], theta1_star=P.theta_star[1],
             lambda_slow=P.lam[0], lambda_fast=P.lam[1], condition_number=P.lam[1] / P.lam[0],
             eigvec_slow=f"({P.V[0, 0]:.3f}, {P.V[1, 0]:.3f})", eigvec_fast=f"({P.V[0, 1]:.3f}, {P.V[1, 1]:.3f})",
             max_learning_rate=2 / P.lam[1], loss_at_best_fit=P.loss_star)
        for name, P in [("raw x (years since 2010)", raw), ("rescaled x (mean 0, sd 1)", std)]
    ])
    (ROOT / "results").mkdir(exist_ok=True)
    dyn.round(5).to_csv(ROOT / "results/gradient_dynamics.csv", index=False)
    runs_df.round(6).to_csv(ROOT / "results/learning_runs.csv", index=False)

    # ---- Figure 2: the learning path on the error landscape ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.9))
    r_raw = runs_df.set_index("run").loc["raw x, eta = 0.9 x max"]
    r_std = runs_df.set_index("run").loc["rescaled x, eta = 0.25"]
    p_raw = out["raw x, eta = 0.9 x max"][0][: int(r_raw.steps_to_goal) + 1]
    p_std = out["rescaled x, eta = 0.25"][0][: int(r_std.steps_to_goal) + 1]
    ts, tsd = raw.theta_star, std.theta_star
    landscape_panel(a1, raw, (-1.5, ts[0] + 3.5), (-0.6, 3.4), p_raw,
                    "(a) Years as they are: a long, narrow valley",
                    "intercept: compute level in 2010 (log₁₀ FLOP)", "slope: growth per year (log₁₀ FLOP)",
                    f"zig-zags into the valley,\nthen crawls along it:\n{int(r_raw.steps_to_goal):,} steps",
                    (5.5, 2.35))
    half = (tsd[0] + 4) / 2
    landscape_panel(a2, std, (-2, tsd[0] + 2), (tsd[1] - half, tsd[1] + half), p_std,
                    "(b) Years rescaled: a round bowl",
                    "intercept: compute level at the average date (log₁₀ FLOP)", "slope: growth per standard deviation of time",
                    f"heads straight for the goal:\n{int(r_std.steps_to_goal)} steps", (1, tsd[1] + 6.5))
    a2.set_aspect("equal")
    fig.text(0.01, -0.06, "Colour = error of the line (lighter = smaller error). Arrows = downhill direction, −∇L. "
             "Orange dots = gradient-descent steps, starting from the same line (y = 0).\n"
             "Panel (b) is drawn to equal scale, so the round bowl shows as circles; panel (a) is stretched vertically, "
             "and its valley is even narrower than it looks.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig2_learning_paths")

    # ---- Figure 3: how many steps learning takes ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    lines = [("raw x, eta = 0.9 x max", ORANGE, "-", "Years as they are"),
             ("rescaled x, eta = 0.25", BLUE, "-", "Years rescaled"),
             ("raw x, eta = 1.02 x max", "#8f1d1c", "--", "Years as they are, step size just above the limit")]
    for name, col, ls, lab in lines:
        P = raw if name.startswith("raw") else std
        path = out[name][0]
        rel = distance_ratio(P, path)
        k = np.arange(len(rel))
        keep = rel < 1e4
        ax.plot(k[keep] + 1, rel[keep] * 100, color=col, ls=ls, lw=2.4)
        r = runs_df.set_index("run").loc[name]
        if pd.notna(r.steps_to_goal):
            ax.plot(r.steps_to_goal + 1, TOL * 100, "o", color=col, ms=8, zorder=5)
            txt = f"{lab}:\ngoal reached after {int(r.steps_to_goal):,} steps"
            xy = (r.steps_to_goal * 1.15 + 1, TOL * 100 * 2.2)
        else:
            txt = f"{lab}:\nnever converges, blows up"
            xy = (1.3, 1500)
        ax.text(*xy, txt, color=col, fontsize=9, fontweight="bold")
    ax.axhline(TOL * 100, color=INK2, lw=0.9, ls=":")
    ax.text(1.05, TOL * 100 * 0.55, "goal: within 1% of the best fit", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 2e4)
    ax.set_ylim(1e-3, 1e4)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e4])
    ax.set_yticklabels(["0.001%", "0.01%", "0.1%", "1%", "10%", "100%", "1,000%", "10,000%"])
    ax.set_xlabel("Gradient-descent step (log scale)")
    ax.set_ylabel("Distance from the best fit\n(% of starting distance, log scale)")
    speedup = r_raw.steps_to_goal / r_std.steps_to_goal
    ax.set_title(f"Rescaling the years makes learning about {speedup:,.0f}× faster", loc="left")
    fig.tight_layout()
    save(fig, "fig3_learning_speed")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print(dyn.round(4).to_string(index=False))
    print()
    print(runs_df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
