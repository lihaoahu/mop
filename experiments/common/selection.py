"""Count selection by an ordering anchor and a most-separated subset.

One rule, used by the simulations and by the application, so that a count
reported anywhere in the paper comes from the same procedure. The procedure is
deterministic and has no tuning constant beyond the two stated below.

1. Anchor. The largest count on the grid is the number of strict orderings,
   ``A!``, which is the most components a preference can distinguish by its
   ordering alone. It is fitted once from one component per ordering, the
   utilities of an ordering being one log-odds unit per rank against the
   benchmark, with uniform weights.
2. Pool. The anchor is over-split on purpose, so a component carrying less than
   one judgment's worth of weight is a fragment of a component that absorbed it
   rather than structure of its own; components at or above ``1/n`` form the pool.
3. Chain. One component at a time. The mode at the count below is taken as given,
   each pool component it does not already contain is inserted with weight
   ``1/k`` and the rest scaled to ``1-1/k``, and the insertion whose short run
   ends lowest on the criterion starts the fit that is then run to convergence.
4. Counts. Visited upward from one and stopped once the criterion has risen
   ``PATIENCE`` times in succession, since above its minimum it rises by the
   penalty of an added component.

Divergence is used rather than weight because a fragment family carries small
weight and near-zero mutual divergence, while a genuine small component of the
same weight is far from everything else.
"""

from __future__ import annotations

import itertools
from math import factorial

import numpy as np

#: consecutive rises in the criterion that end the upward search for the minimum
PATIENCE = 3

#: a component counts as structure only if its weight reaches one judgment's share
def pool_floor(n_judgments):
    """Lowest weight an anchor component needs to enter the pool.

    The anchor's weights are shares of the judgments, so a component below ``1/n``
    carries less than one judgment's worth of support: it is a fragment of a
    component that absorbed it, not structure of its own. The threshold is
    therefore set by the sample rather than fixed, which matters because the
    validation designs fit 500 judgments where the application fits 5,400.
    """
    return 1.0 / float(n_judgments)


def anchor_count(n_alternatives):
    """Largest count on the grid: the number of strict orderings, ``A!``."""
    return int(factorial(int(n_alternatives)))


def ordering_initial_values(n_alternatives, n_columns, phi0):
    """One initial component per strict ordering of the alternatives.

    Component j of the anchor starts at the utilities implied by the j-th strict
    ordering, one log-odds unit per rank, relative to the benchmark alternative.
    Every ordering is present once and the weights start uniform, so the anchor
    fit begins from the whole set of orderings the data can express rather than
    from a clustering heuristic.
    """
    n_alt = int(n_alternatives)
    rows = []
    for perm in itertools.permutations(range(n_alt)):
        score = np.empty(n_alt)
        for rank, alternative in enumerate(perm):
            score[alternative] = n_alt - 1 - rank
        rows.append(score[:n_alt - 1] - score[n_alt - 1])
    u0 = np.asarray(rows, dtype=float)[:, :n_columns]
    phi0 = np.full(len(u0), float(phi0))
    pi0 = np.full(len(u0), 1.0 / len(u0))
    return u0, phi0, pi0


def divergence_matrix(u, phi, X):
    """Mean symmetric KL between every pair of components' predictive densities.

    Component p predicts ``N(x'u_p, phi_p)`` for a judgment with design row x, so
    the KL between two components has a closed form at each judgment and the data
    average is the divergence both terms of the subset score read. It is
    invariant to the weights, which is what lets a genuine small component
    survive where a fragment does not.
    """
    mu = X @ u.T
    k = len(phi)
    d = np.zeros((k, k))
    for a in range(k):
        for b in range(a + 1, k):
            diff = (mu[:, a] - mu[:, b]) ** 2
            kl_ab = 0.5 * (np.log(phi[b] / phi[a])
                           + (phi[a] + diff) / phi[b] - 1.0)
            kl_ba = 0.5 * (np.log(phi[a] / phi[b])
                           + (phi[b] + diff) / phi[a] - 1.0)
            d[a, b] = d[b, a] = float(np.mean(0.5 * (kl_ab + kl_ba)))
    return d


def subset_score(d, comb, pool, pi):
    """Separation within the subset minus the mass-weighted distance to the pool."""
    comb = list(comb)
    inside = [d[i, j] for i, j in itertools.combinations(comb, 2)]
    separation = float(np.mean(inside)) if inside else 0.0
    rest = [i for i in pool if i not in comb]
    total = float(np.sum([pi[i] for i in pool]))
    if not rest:
        return separation, separation, 0.0
    weights = np.array([pi[i] for i in rest], dtype=float)
    near = np.array([min(d[i, j] for j in comb) for i in rest], dtype=float)
    coverage = float(np.sum(weights * near) / total)
    return separation - coverage, separation, coverage


def _score(d, comb, pool, pi):
    """``subset_score`` on prepared arrays: returns (score, separation, coverage)."""
    comb = np.asarray(comb, dtype=int)
    rest = np.setdiff1d(np.asarray(pool, dtype=int), comb)
    if comb.size > 1:
        sub = d[np.ix_(comb, comb)]
        separation = float(sub.sum() / (comb.size * (comb.size - 1)))
    else:
        separation = 0.0
    if rest.size == 0:
        return separation, separation, 0.0
    near = d[np.ix_(rest, comb)].min(axis=1)
    coverage = float(pi[rest] @ near / pi[np.asarray(pool)].sum())
    return separation - coverage, separation, coverage


def _score_arrays(dsub, w, total, idx):
    """Separation minus coverage for the subset ``idx`` of the pool.

    ``dsub`` is the pool's divergence matrix, ``w`` its weights and ``total``
    their sum. Written on prepared arrays because the search calls it thousands
    of times per count.
    """
    m = dsub.shape[0]
    k = idx.size
    if k > 1:
        sub = dsub[np.ix_(idx, idx)]
        separation = float(sub.sum() / (k * (k - 1)))
    else:
        separation = 0.0
    mask = np.ones(m, dtype=bool)
    mask[idx] = False
    if not mask.any():
        return separation, separation, 0.0
    near = dsub[np.ix_(np.flatnonzero(mask), idx)].min(axis=1)
    coverage = float(w[mask] @ near) / total
    return separation - coverage, separation, coverage


def _grow(dsub, w, total, seed, k):
    """Add components one at a time, each the one that raises the score most."""
    idx = list(seed)
    m = dsub.shape[0]
    while len(idx) < k:
        taken = np.zeros(m, dtype=bool)
        taken[idx] = True
        best, best_value = None, -np.inf
        for candidate in np.flatnonzero(~taken):
            value = _score_arrays(dsub, w, total,
                                  np.array(idx + [int(candidate)]))[0]
            if value > best_value:
                best, best_value = int(candidate), value
        idx.append(best)
    return np.array(idx)


def _polish(dsub, w, total, idx, k):
    """Single-swap local improvement: exchange one member for one outsider."""
    m = dsub.shape[0]
    current = _score_arrays(dsub, w, total, idx)[0]
    improved = True
    while improved:
        improved = False
        outside = np.setdiff1d(np.arange(m), idx)
        for pos in range(k):
            for candidate in outside:
                trial = idx.copy()
                trial[pos] = candidate
                value = _score_arrays(dsub, w, total, trial)[0]
                if value > current + 1e-12:
                    idx, current, improved = trial, value, True
                    outside = np.setdiff1d(np.arange(m), idx)
    return idx


def best_subset(d, k, pool, pi):
    """The k-subset of the pool with the largest separation minus coverage.

    Separation is the mean divergence within the subset, which wants to be large
    so the starts say different things. Coverage is the weight-averaged divergence
    from each excluded component to its nearest member, divided by the pool's
    total weight, which wants to be small so the subset still stands for the whole
    pool; weighting coverage by weight is what keeps a fragment from outvoting a
    component that carries a tenth of the judgments.

    The search is deterministic and bounded: it grows from three fixed seeds and
    then exchanges one member at a time until no exchange improves the score. A
    0-1 program returns the same subsets on the pools met here, and is what this
    replaces: on the pools of a deliberately over-split anchor the program spent
    its time proving optimality among subsets that differ by 1e-5, which at the
    sample sizes of the simulations made it the whole cost of a replicate.
    """
    pool = list(pool)
    if k > len(pool):
        return None, float("nan"), {}
    if k <= 1:
        comb = [max(pool, key=lambda i: (-_score(d, [i], pool, pi)[2], -pi[i]))]
        _, sep, cov = _score(d, comb, pool, pi)
        return comb, sep - cov, {"separation": sep, "coverage": cov}
    if k == len(pool):
        score, sep, cov = subset_score(d, pool, pool, pi)
        return pool, score, {"separation": sep, "coverage": cov}

    m = len(pool)
    dsub = np.array([[d[pool[a], pool[b]] if a != b else 0.0 for b in range(m)]
                     for a in range(m)], dtype=float)
    w = np.array([pi[p] for p in pool], dtype=float)
    total = float(w.sum())

    # three starts: empty, the heaviest component, the most divergent pair
    heaviest = int(np.argmax(w))
    flat = dsub + np.tril(np.full_like(dsub, -np.inf))
    far = tuple(int(v) for v in np.unravel_index(np.argmax(flat), dsub.shape))
    seeds = [np.array([], dtype=int), np.array([heaviest]),
             np.array(sorted(far), dtype=int)]

    best, best_value, best_parts = None, -np.inf, {}
    for seed in seeds:
        idx = _grow(dsub, w, total, seed[:k], k)
        idx = _polish(dsub, w, total, idx, k)
        value, sep, cov = _score_arrays(dsub, w, total, idx)
        if value > best_value + 1e-12:
            best, best_value = idx, value
            best_parts = {"separation": sep, "coverage": cov}
    # sorted by pool index, so the same subset always enters the fit in the same
    # order and the component labels of a table do not depend on how the search
    # happened to reach it
    return [pool[i] for i in np.sort(best)], best_value, best_parts


def chain_candidates(cur, pool, u_a, phi_a, pi_a):
    """The starts one count is allowed: the mode below with one pool component added.

    At the first count there is no mode below, so every pool component is tried on
    its own. Above it, a component the mode already contains is skipped, since
    inserting it again would rebuild the mode that was just fitted.
    """
    out = []
    if cur is None:
        for j in pool:
            out.append((u_a[[j]], phi_a[[j]], np.array([1.0]), {"insert": int(j)}))
        return out
    k = len(cur[2]) + 1
    share = 1.0 / k                     # no information about the newcomer's size
    for j in pool:
        cos = u_a[j] @ cur[0].T / (np.linalg.norm(u_a[j]) * np.linalg.norm(cur[0], axis=1))
        if np.max(cos) > 0.995:
            continue
        out.append((np.vstack([cur[0], u_a[[j]]]), np.r_[cur[1], phi_a[j]],
                    np.r_[cur[2] * (1 - share), share], {"insert": int(j)}))
    return out


def pick_insertion(fit, k, candidates):
    """The insertion whose crude fit puts the criterion lowest.

    The criterion evaluated at an inserted configuration, without refitting, ranks
    the insertions badly: the added component's utilities and weight are still far
    from where they will settle, so a screen on the plugged-in value keeps the wrong
    one and the chain inherits the mistake at every count above. A short EM run from
    each insertion costs little and ranks them well, so the choice is made on the
    criterion of that crude fit and only the winner is refined.
    """
    best = None
    for u_s, phi_s, pi_s, note in candidates:
        out = fit(k, u_s, phi_s, pi_s, crude=True)
        if best is None or out[3] < best[0]:
            best = (out[3], u_s, phi_s, pi_s, note)
    return best[1], best[2], best[3], best[4]


def select_counts(fit, X, y, s2, k_max=None, patience=PATIENCE, trace=None):
    """Anchor, pool and one chain of counts; return the criterion's minimum.

    ``fit(k, u0, phi0, pi0, crude=False)`` must return ``(u, phi, pi, bic, payload)``,
    where the arrays are the fitted mode, ``bic`` its criterion and ``payload``
    whatever the caller wants back; ``crude=True`` asks for a short run used only to
    rank insertions. The driver owns the start and the order in which counts are
    visited, so the same rule serves every observation family.

    There is one start per count and one chain: the mode below, with one component
    the anchor put weight on added. Which component is decided by the criterion of a
    crude fit from each insertion, and only the winner is refined, so a count's
    candidate is never discarded in favour of a different start that would have to
    be justified separately.
    """
    n_alternatives = X.shape[1] + 1
    if k_max is None:
        k_max = anchor_count(n_alternatives)

    u0, phi0, pi0 = ordering_initial_values(n_alternatives, X.shape[1], s2)
    u_a, phi_a, pi_a, bic_a, payload_a = fit(k_max, u0, phi0, pi0)
    pool = [i for i in range(len(pi_a)) if pi_a[i] >= pool_floor(len(y))]
    if not pool:
        pool = [int(np.argmax(pi_a))]

    curve = {k_max: float(bic_a)}
    payloads = {k_max: payload_a}
    route = {k_max: {"insert": None}}
    upper = min(k_max - 1, len(pool))
    seen = []
    stopped = "reached the anchor"
    cur = None
    for k in range(1, upper + 1):
        candidates = chain_candidates(cur, pool, u_a, phi_a, pi_a)
        if not candidates:
            stopped = f"nothing left to add at k={k}"
            break
        u_s, phi_s, pi_s, note = pick_insertion(fit, k, candidates)
        _u, _phi, _pi, bic_k, payload_k = fit(k, u_s, phi_s, pi_s)
        curve[k] = float(bic_k)
        payloads[k] = payload_k
        route[k] = note
        cur = (_u, _phi, _pi)
        seen.append(float(bic_k))
        if len(seen) > patience and all(
                seen[i + 1] > seen[i] for i in range(len(seen) - 1 - patience,
                                                     len(seen) - 1)):
            stopped = f"criterion rose at k={k - patience} to k={k}"
            break

    defined = {k: v for k, v in curve.items() if np.isfinite(v)}
    best_k = min(defined, key=defined.get)
    info = {"anchor_k": int(k_max), "pool": pool, "curve": curve,
            "stopped": stopped, "n_fits": len(curve), "route": route}
    if trace is not None:
        trace.update(info)
        trace["payloads"] = payloads
    return best_k, payloads[best_k], info, payloads
