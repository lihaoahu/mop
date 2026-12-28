"""Count selection over a grid, for index-coded judgments.

Shared by the validation section and the holdout evaluation: same starts, same
criterion, same grid.
"""


from __future__ import annotations

import numpy as np
from scipy.special import logit

from mop import inference
from mop.pairwise_comparison import PairwiseComparison, comparisons2regression

from .params import CRUDE, lambda_pi, lambda_sigma_for, lambda_u
from .selection import select_counts

EPS = 1e-10


def fit_mop(pairs, n_alternatives, max_K=None, s2=None):
    """Fit every count the rule visits and return the criterion's minimum.

    The start and the order in which counts are visited are those of
    :mod:`common.selection`, the same rule the application uses: an anchor at the
    number of strict orderings, a pool of its non-fragment components, the
    most-separated subset at each count, and an upward traversal that stops once
    the criterion has risen three times in succession.
    """
    name_to_id = {i: i + 1 for i in range(n_alternatives)}
    pcv = [PairwiseComparison(
        former_id=name_to_id[int(p["ft"])],
        latter_id=name_to_id[int(p["lt"])],
        agent_id=1, judgment=p["score"],
    ) for p in pairs]

    link_fns = [lambda s, _eps=EPS: logit(np.clip(s, _eps, 1 - _eps))]
    X, y, _ = comparisons2regression(pcv, link_fns)
    nJ = len(pcv)
    lu, lpi, ls = lambda_u, lambda_pi, lambda_sigma_for(nJ)
    phi0_prior = float(inference.prior_mode_phi0(X, y)) if s2 is None else float(s2)

    def fit(k, u0, phi0, pi0, crude=False):
        result = inference.fit_mixture(pcv, link_fns, k, lambda_u=lu, lambda_pi=lpi,
                                       lambda_sigma=ls, s2=s2, u_init=u0,
                                       sigma2_init=phi0, mp_init=pi0,
                                       **CRUDE if crude else {})
        weights = np.array([pr.priority_vector for pr in result.priorities], float)
        u = np.log(weights[:, :-1] / weights[:, [-1]])
        phi = np.array([pr.inconsistency_level for pr in result.priorities])
        pi = np.asarray(result.mixture_probabilities, float)
        value = float(inference.bic(pcv, result, link_fns, lambda_u=lu,
                                    lambda_sigma=ls, lambda_pi=lpi, s2=s2,
                                    design=(X, y)))
        return u, phi, pi, value, result

    best_k, best, _info, _payloads = select_counts(fit, X, y, s2=phi0_prior,
                                                   k_max=max_K)

    w_avg = np.zeros(n_alternatives)
    for pi, pr in zip(best.mixture_probabilities, best.priorities):
        w_avg += np.array(pr.priority_vector) * pi

    return {
        "k": best_k,
        "priorities": np.array([pr.priority_vector for pr in best.priorities]),
        "pis": best.mixture_probabilities.copy(),
        "sigma2": np.array([pr.inconsistency_level for pr in best.priorities]),
        "weighted_priority": w_avg,
        "bic": float(inference.bic(pcv, best, link_fns, lambda_u=lu,
                                   lambda_sigma=ls, lambda_pi=lpi, s2=s2,
                                   design=(X, y))),
    }
