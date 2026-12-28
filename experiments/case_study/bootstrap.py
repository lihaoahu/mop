"""Article-level bootstrap of the selected count, on the pipeline's own rule.

Judgments are not independent: they come from 1,280 articles, each contributing
several comparisons, and a resample of judgments would treat the 4.2 judgments an
article contributes on average as independent evidence. The article is therefore
the unit: a draw takes 1,280 articles with replacement and keeps every usable
judgment of each, so a draw holds about 5,400 judgments of which roughly 63 per
cent of the articles appear at least once.

Every draw is put through :func:`case_study.estimator.run_mop`, the same rule that
produces the reported count, so a draw's count is comparable with the estimate it
is resampling. Nothing about the draw is special-cased: the anchor, the pool
floor, the subset program and the stopping rule all apply as they do to the
estimate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from case_study.estimator import load_articles, load_pairs, run_mop   # noqa: E402
from common.parallel import run, seeds                               # noqa: E402
from common.paths import result, T                                   # noqa: E402

RESULTS = result("bootstrap.json")
DEGENERATE_PI = 0.01
MIN_JUDGMENTS = 200


def _rep(job):
    """One draw: resample articles, refit, report the selected count and the fit."""
    articles, seed = job
    rng = np.random.default_rng(seed)
    n_articles = len(articles)
    pick = rng.integers(0, n_articles, size=n_articles)
    pairs = [p for i in pick for p in articles[i]]
    if len(pairs) < MIN_JUDGMENTS:
        return {"rep": -1, "skipped": True, "why": "too few judgments in the draw"}

    trace = {}
    k, best, utility, n_j = run_mop(pairs, trace=trace)
    mixture = best["mixture"]
    return {"k": int(k),
            "bic": float(best["bic"]),
            "curve": {str(a): float(v) for a, v in trace["bic_vals"].items()},
            "pi": [float(x) for x in mixture["pis"]],
            "phi": [float(x) for x in mixture["inconsistencies"]],
            "w": [[float(y) for y in pr] for pr in mixture["priorities"]],
            "utility": [float(x) for x in utility],
            "n": int(n_j),
            "distinct_articles": int(len(set(pick.tolist()))),
            "fits": int(trace["n_fits"])}


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def match(reference, candidate):
    """Best assignment of candidate rows to reference rows by cosine."""
    nr, nc = len(reference), len(candidate)
    if nc < nr:
        return [-1] * nr
    scores = np.array([[_cos(reference[i], candidate[j]) for j in range(nc)]
                       for i in range(nr)])
    best, best_score = None, -np.inf
    for perm in permutations(range(nc), nr):
        value = sum(scores[i, perm[i]] for i in range(nr))
        if value > best_score:
            best, best_score = perm, value
    return list(best)


def _percentile(values, q):
    return float(np.percentile(np.asarray(values, float), q)) if len(values) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    articles = load_articles()
    flat = load_pairs()
    print(f"{len(articles)} articles, {len(flat)} judgments")

    t0 = time.perf_counter()
    trace = {}
    point_k, point, utility, _ = run_mop(flat, trace=trace)
    print(f"point estimate: K={point_k}  BIC={point['bic']:.1f}  "
          f"({time.perf_counter() - t0:.1f}s)")
    for k, v in sorted(trace["bic_vals"].items()):
        print(f"  K={k}  BIC {v:11.2f}")
    mixture = point["mixture"]
    print(f"  pi {np.round(mixture['pis'], 4)}   phi {np.round(mixture['inconsistencies'], 3)}")
    reference = np.asarray(mixture["priorities"], float)
    best_aggregate = int(np.argmax(utility))

    print(f"\ncluster bootstrap over articles, {args.reps} draws of "
          f"{len(articles)} articles")
    t0 = time.perf_counter()
    rows = run(_rep, [(articles, s) for s in seeds(args.seed, args.reps)],
               jobs=args.jobs)
    rows = [r for r in rows if not r.get("skipped")]
    print(f"  {len(rows)} usable draws in {time.perf_counter() - t0:.0f}s")

    ks = [r["k"] for r in rows]
    counts = {str(k): int(ks.count(k)) for k in sorted(set(ks))}
    share = float(np.mean([k == point_k for k in ks])) if ks else float("nan")
    print(f"  selected K: {counts}")
    print(f"  share at the point estimate (K={point_k}): {share:.3f}")
    print(f"  draws with a component below pi={DEGENERATE_PI}: "
          f"{np.mean([min(r['pi']) < DEGENERATE_PI for r in rows]):.3f}")

    # align the draws that returned the point estimate's count, then recur
    same = [r for r in rows if r["k"] == point_k]
    recurrence, pi_lo, pi_hi, phi_lo, phi_hi = [], [], [], [], []
    if same:
        aligned = [match(reference, np.asarray(r["w"], float)) for r in same]
        for i in range(len(reference)):
            hits, cosines = 0, []
            for r, idx in zip(same, aligned):
                if idx[i] >= 0:
                    cosines.append(_cos(reference[i], np.asarray(r["w"], float)[idx[i]]))
                    hits += int(cosines[-1] > 0.95)
            recurrence.append(hits / len(same))
            pis = [r["pi"][idx[i]] for r, idx in zip(same, aligned) if idx[i] >= 0]
            phis = [r["phi"][idx[i]] for r, idx in zip(same, aligned) if idx[i] >= 0]
            pi_lo.append(_percentile(pis, 5)); pi_hi.append(_percentile(pis, 95))
            phi_lo.append(_percentile(phis, 5)); phi_hi.append(_percentile(phis, 95))
        print(f"\n  {len(same)} draws at K={point_k}, aligned by cosine")
        for i, v in enumerate(recurrence):
            print(f"    C{i + 1}: pi={mixture['pis'][i]:.3f}  recurs in {v:.2f}  "
                  f"pi [{pi_lo[i]:.3f}, {pi_hi[i]:.3f}]  "
                  f"phi [{phi_lo[i]:.2f}, {phi_hi[i]:.2f}]")

    first = np.mean([int(np.argmax(r["utility"])) == best_aggregate for r in rows
                     if len(r["utility"]) == len(T)]) if rows else float("nan")
    print(f"\n  aggregate first place is the same alternative in {first:.3f} of draws")

    out = {
        "design": {"source": "case study, energy types",
                   "n_articles": len(articles), "n_judgments": len(flat),
                   "reps": args.reps, "seed": args.seed, "seed_stride": 1000003,
                   "resampling_unit": "article",
                   "draw": "n_articles with replacement, all judgments kept",
                   "criterion": "BIC = -2 lnL + d ln n",
                   "degenerate_pi": DEGENERATE_PI},
        "point": {"k": int(point_k), "bic": float(point["bic"]),
                  "curve": {str(k): float(v) for k, v in trace["bic_vals"].items()},
                  "pi": [float(x) for x in mixture["pis"]],
                  "phi": [float(x) for x in mixture["inconsistencies"]],
                  "w": [[float(y) for y in pr] for pr in mixture["priorities"]],
                  "utility": [float(x) for x in utility],
                  "stopped": trace["stopped"]},
        "bootstrap": {"usable": len(rows), "k_counts": counts,
                      "share_at_point": share,
                      "component_recurrence": recurrence,
                      "pi_interval": [[lo, hi] for lo, hi in zip(pi_lo, pi_hi)],
                      "phi_interval": [[lo, hi] for lo, hi in zip(phi_lo, phi_hi)],
                      "aligned_draws": len(same),
                      "degenerate_share": float(np.mean(
                          [min(r["pi"]) < DEGENERATE_PI for r in rows])) if rows else float("nan"),
                      "first_place_agreement": float(first)},
        "per_draw": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
