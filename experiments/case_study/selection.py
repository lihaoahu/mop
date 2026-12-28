"""Count selection for the corpus, on the rule shared with the simulations.

The count is not read off one start per candidate count: a K-Ridge start settles
into different local optima at different counts (54 nats short at three
components, 3 nats short at four on the corpus here), so a curve built that way
compares fits of unequal quality and the margins between adjacent counts carry
that error.

The start and the order in which counts are visited live in
:mod:`common.selection`, so the application and the simulations select by one
rule. This module adds what is specific to the corpus: the criterion the tables
report, the log-posterior used as a diagnostic, and the record of which start
each count received.
"""

from __future__ import annotations

import numpy as np

from common.selection import (                                  # noqa: F401
    PATIENCE,
    anchor_count,
    best_subset,
    chain_candidates,
    divergence_matrix,
    ordering_initial_values,
    pool_floor,
)
from mop import inference
from mop.criteria import degrees_of_freedom


def mode_arrays(result, n_columns):
    """Utilities, dispersions and weights of a fitted result, as arrays."""
    k = len(result.priorities)
    u = np.zeros((k, n_columns))
    for i, pr in enumerate(result.priorities):
        w = np.asarray(pr.priority_vector, float)
        u[i] = np.log(w[:-1] / w[-1])
    phi = np.array([float(pr.inconsistency_level) for pr in result.priorities])
    return u, phi, np.asarray(result.mixture_probabilities, float)


def posterior(u, phi, pi, X, y, lambda_u, lambda_sigma, lambda_pi, s2):
    """The log-posterior the fit maximises; a diagnostic, not the criterion."""
    return float(inference.penalized_log_likelihood(
        X, y, u, phi, pi, lambda_u, lambda_sigma, lambda_pi, s2))


def standard_bic(u, phi, pi, X, y, n_free=None):
    """``-2 lnL + d ln n`` at the fitted estimate, with no prior density term."""
    ll = float(inference.log_likelihood(X, y, u, phi, pi))
    df = n_free if n_free is not None else degrees_of_freedom(
        X.shape[1] + 1, len(pi), True)
    return -2.0 * ll + df * float(np.log(len(y)))


def select(pcv, X, y, fit, k_max=None, lambda_u=1e-6, lambda_sigma=None,
           lambda_pi=1.0, s2=None, trace=None):
    """Anchor, pool and one chain of counts; rank by the criterion.

    ``fit(pcv, k, u0, phi0, pi0, crude=False)`` returns a fitted result. ``k_max``
    defaults to :func:`anchor_count`, the number of strict orderings. Nothing here
    draws a random number: the anchor starts from the ordering matrix, and each
    count is the mode below with one anchor component added, the component being
    the one whose crude fit puts the criterion lowest.
    """
    n_alt = X.shape[1] + 1
    if k_max is None:
        k_max = anchor_count(n_alt)
    if s2 is None:
        s2 = float(inference.prior_mode_phi0(X, y))

    u_r, phi_r, pi_r = ordering_initial_values(n_alt, X.shape[1], s2)
    anchor = fit(pcv, k_max, u_r, phi_r, pi_r)
    u_a, phi_a, pi_a = mode_arrays(anchor, X.shape[1])
    pool = [i for i in range(len(pi_a)) if pi_a[i] >= pool_floor(len(y))]
    if not pool:
        pool = [int(np.argmax(pi_a))]
    d = divergence_matrix(u_a, phi_a, X)

    def record(result, note):
        u, phi, pi = mode_arrays(result, X.shape[1])
        return {"k": int(len(pi)),
                "bic": standard_bic(u, phi, pi, X, y),
                "posterior": posterior(u, phi, pi, X, y, lambda_u, lambda_sigma,
                                       lambda_pi, s2),
                "pi": pi.tolist(), "phi": phi.tolist(), "u": u.tolist(),
                "init": note}

    curve = {k_max: record(anchor, {"kind": "anchor", "pool": pool})}
    models = {k_max: anchor}

    # upward from one, stopping once the criterion has risen PATIENCE times in a
    # row: below the minimum it falls, so a run of rises means the minimum is
    # already behind and the counts ahead cost a fit each to confirm nothing
    upper = min(k_max - 1, len(pool))
    seen = []
    stopped = "reached the anchor"
    prev = None
    for k in range(1, upper + 1):
        candidates = chain_candidates(prev, pool, u_a, phi_a, pi_a)
        if not candidates:
            stopped = f"nothing left to add at k={k}"
            break
        # rank the insertions by a crude fit, then refine the winner: the value of
        # the plugged-in configuration itself ranks them badly
        best = None
        for u_s, phi_s, pi_s, note in candidates:
            out = fit(pcv, k, u_s, phi_s, pi_s, crude=True)
            u_o, phi_o, pi_o = mode_arrays(out, X.shape[1])
            value = standard_bic(u_o, phi_o, pi_o, X, y)
            if best is None or value < best[0]:
                best = (value, u_s, phi_s, pi_s, note)
        result = fit(pcv, k, best[1], best[2], best[3])
        u_o, phi_o, pi_o = mode_arrays(result, X.shape[1])
        curve[k] = record(result, {"kind": "insert", "insert": best[4]["insert"],
                                   "k": k})
        models[k] = result
        prev = (u_o, phi_o, pi_o)
        seen.append(curve[k]["bic"])
        if len(seen) > PATIENCE and all(
                seen[i + 1] > seen[i] for i in range(len(seen) - 1 - PATIENCE,
                                                     len(seen) - 1)):
            stopped = f"criterion rose at k={k - PATIENCE} to k={k}"
            break

    defined = {k: v["bic"] for k, v in curve.items() if np.isfinite(v["bic"])}
    best_k = min(defined, key=defined.get) if defined else None
    out = {"anchor": {"k": int(len(pi_a)), "pi": pi_a.tolist(), "pool": pool,
                      "k_max": int(k_max)},
           "divergence": d.tolist(),
           "curve": {str(k): float(v["bic"]) for k, v in curve.items()},
           "gaps": ({str(k): float(v - defined[best_k]) for k, v in defined.items()}
                    if best_k is not None else {}),
           "best_k": int(best_k) if best_k is not None else None,
           "fits": {str(k): v for k, v in curve.items()},
           "stopped": stopped,
           "n_fits": len(curve)}
    if trace is not None:
        trace.update(out)
        trace["models"] = models
    return out, models
