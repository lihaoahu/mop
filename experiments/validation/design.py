"""What a few strength judgments buy: the mixed protocol of Section 2.3.

A design records the direction of every comparison and the strength of M of them, on a
pair the direction data already separate.  The script reports three things.

1. Invariance.  With no strength judgment the maximized binomial likelihood is unchanged
   by rescaling the utilities and the dispersion together, so the fitted level carries no
   information from the data; the numerical check evaluates that profile on a grid.
2. Conditional precision.  Given the direction data, the M strength responses on a pair
   with gap ``eta`` are ``Normal(tau*eta, tau**2)``; the observed standard deviation of
   their MLE is compared with ``1/sqrt(2M + G)`` of Theorem 1(4).
3. Recovery in the full mixed fit.  The same design is fitted with the mixed response and
   the priors of the paper, with the prior scale at the design value as in Table 1, and
   the relative error of the recovered level is reported as M grows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.mixed import MixedResponse                                  # noqa: E402
from common.parallel import run as run_parallel                         # noqa: E402
from common.paths import result                                         # noqa: E402
from mop.general_fit import fit_map                                     # noqa: E402
from mop.pairwise_comparison import PairwiseComparison, comparisons2regression  # noqa: E402

A = 4
U = np.array([2.5, 1.0, -0.5, 0.0])   # the fourth alternative is the benchmark
PHI = 1.0
TAU = float(np.sqrt(PHI))
PAIR = (1, 3)                    # ids are 1-based; the gap is 3.0 = 3 tau
GAP = float(U[PAIR[0] - 1] - U[PAIR[1] - 1])
N_DIRECTION = 500
M_GRID = [1, 2, 5, 10, 25]
LAMBDA_U = 1e-6
LAMBDA_PI = 1.0
N_CONDITIONAL = 2000


def direction_data(rng, n=N_DIRECTION):
    """Ordered pairs with the direction the true state implies."""
    out = []
    for _ in range(n):
        i, j = rng.choice(A, size=2, replace=False)
        eta = U[i] - U[j]
        b = float(rng.uniform() < expit(eta / TAU))
        out.append((int(i) + 1, int(j) + 1, b))
    return out


def make_data(rng, M):
    """Direction rows on all pairs plus M strength rows on PAIR."""
    rows = direction_data(rng)
    mask = [False] * len(rows)
    for _ in range(M):
        y = GAP + rng.normal(0.0, TAU)
        rows.append((PAIR[0], PAIR[1], float(y)))
        mask.append(True)
    pc = [PairwiseComparison(int(i), int(j), 1, float(v)) for i, j, v in rows]
    return pc, np.array(mask, dtype=bool)


def _design(pc, mask):
    X, y, _ = comparisons2regression(pc, [float])
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    return X, y, ~mask


def direction_start(pc, mask):
    """Ridge logistic fit of the direction rows only; the scale is set to one."""
    X, y, d = _design(pc, mask)

    def f(u):
        eta = X[d] @ u
        return -float(np.sum(y[d] * eta - np.logaddexp(0.0, eta))) + 0.5 * LAMBDA_U * float(u @ u)

    def g(u):
        eta = X[d] @ u
        return -(X[d].T @ (y[d] - expit(eta))) + LAMBDA_U * u

    return minimize(f, np.zeros(X.shape[1]), jac=g, method="L-BFGS-B").x


def fit_mixed(pc, mask):
    """MAP of the mixed protocol at P = 1, with the priors of Section 2.6."""
    n = len(pc)
    model = fit_map(
        pc, MixedResponse(mask), 1,
        lambda_u=LAMBDA_U, lambda_pi=LAMBDA_PI,
        lambda_sigma=n / 50.0, s2=PHI,
        u_init=direction_start(pc, mask)[None, :], pi_init=[1.0], phi_init=PHI,
        max_iter=3000,
    )
    return float(model.priorities[0].inconsistency_level)


def one_trial(task):
    seed, M = task
    rng = np.random.default_rng(seed)
    if M == 0:
        pc, mask = make_data(rng, 0)
        return {"M": 0, "seed": seed, "phi": fit_mixed(pc, mask)}
    pc, mask = make_data(rng, M)
    return {"M": M, "seed": seed, "phi": fit_mixed(pc, mask)}


def invariance_check():
    """The maximized binomial likelihood on the rescaling orbit, on a grid of phi."""
    rng = np.random.default_rng(20261216)
    rows = direction_data(rng)
    pc = [PairwiseComparison(int(i), int(j), 1, float(v)) for i, j, v in rows]
    mask = np.zeros(len(pc), dtype=bool)
    X, y, d = _design(pc, mask)
    u = direction_start(pc, mask)

    def ll(phi):
        eta = X[d] @ (np.sqrt(phi) * u)
        z = eta / np.sqrt(phi)
        return float(np.sum(y[d] * z - np.logaddexp(0.0, z)))

    grid = [0.25, 0.5, 1.0, 2.0, 4.0]
    vals = [ll(p) for p in grid]
    return {
        "phi_grid": grid,
        "max_loglik": vals,
        "max_abs_deviation": float(np.max(np.abs(np.asarray(vals) - vals[2]))),
    }


def conditional_mle(y, gap=GAP):
    """MLE of tau from Normal(tau*gap, tau^2) responses, the direction data held fixed."""
    y = np.asarray(y, float)

    def nll(tau):
        return float(len(y) * np.log(tau) + 0.5 * np.sum((y - tau * gap) ** 2) / tau ** 2)

    return float(minimize_scalar(nll, bounds=(0.05, 8.0), method="bounded").x)


def conditional_precision(M, reps=N_CONDITIONAL, seed=515151):
    rng = np.random.default_rng(seed + M)
    hat = np.array([conditional_mle(GAP + rng.normal(0.0, TAU, M)) for _ in range(reps)])
    G = M * GAP ** 2
    return {
        "reps": reps,
        "mean_tau": float(hat.mean()),
        "sd_tau": float(hat.std(ddof=1)),
        "theory_sd_tau": float(1.0 / np.sqrt(2.0 * M + G)),
    }


def summarise(values):
    v = np.asarray(values, float)
    tau = np.sqrt(v)
    return {
        "reps": int(len(v)),
        "mean_phi": float(v.mean()),
        "median_phi": float(np.median(v)),
        "mean_tau": float(tau.mean()),
        "sd_tau": float(tau.std(ddof=1)),
        "rel_rmse_tau": float(np.sqrt(np.mean((tau - TAU) ** 2)) / TAU),
        "rel_rmse_phi": float(np.sqrt(np.mean((v - PHI) ** 2)) / PHI),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks = [(100000 + 1000 * M + r, M) for M in M_GRID for r in range(args.reps)]
    rows = run_parallel(one_trial, tasks, args.jobs)

    joint = {}
    for M in M_GRID:
        vals = [r["phi"] for r in rows if r["M"] == M]
        stats = summarise(vals)
        G = M * GAP ** 2
        stats["theory_sd_tau"] = float(1.0 / np.sqrt(2.0 * M + G))
        stats["conditional"] = conditional_precision(M)
        joint[str(M)] = stats
        print(f"M={M:2d}  mean phi {stats['mean_phi']:.3f}  "
              f"rel RMSE tau {stats['rel_rmse_tau']:.3f}  "
              f"theory {stats['theory_sd_tau']:.3f}  "
              f"cond sd {stats['conditional']['sd_tau']:.3f}")

    # no strength judgment: the fitted level must be the same whatever the data
    no_strength = [one_trial((200000 + r, 0))["phi"] for r in range(5)]
    print("M=0 fitted levels:", [round(x, 4) for x in no_strength])

    payload = {
        "design": {
            "A": A, "utilities": U.tolist(), "phi": PHI, "tau": TAU,
            "strength_pair": list(PAIR), "gap": GAP, "n_direction": N_DIRECTION,
            "M_grid": M_GRID, "reps_per_cell": args.reps,
            "lambda_u": LAMBDA_U, "lambda_pi": LAMBDA_PI,
            "lambda_sigma": "n/50", "prior_scale": PHI,
        },
        "invariance": invariance_check(),
        "joint": joint,
        "no_strength_fits": no_strength,
    }
    out = Path(args.out) if args.out else result("design.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"written: {out}   ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
