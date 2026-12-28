"""Mean allocation responsibility of each dimension's judgments on the overall fit.

Table 3 of the paper: for each evaluation dimension, the average posterior
responsibility of that dimension's judgments over the preference states, with
the states ordered by weight (C1..C4, the order of Table 2).  The allocation
posterior comes from the pooled four-state fit; no fit is run per dimension.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.paths import DIMS, ENERGY_PAIRS, T, TYPE_MAP, result
from case_study.estimator import as_pcvector, design, run_mop
from mop.inference import e_gamma


def load_rows():
    """Pooled judgments with their dimension label, in fitting order."""
    rows = []
    with open(ENERGY_PAIRS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for p in r.get("comparison_pairs", []):
                ft = TYPE_MAP.get(p.get("former_type", ""), "")
                lt = TYPE_MAP.get(p.get("latter_type", ""), "")
                if ft in T and lt in T and ft != lt:
                    rows.append({"ft": ft, "lt": lt,
                                 "score": float(p.get("score", 0.5)),
                                 "dimension": p.get("dimension")})
    return rows


def main() -> None:
    rows = load_rows()
    pairs = [{"ft": r["ft"], "lt": r["lt"], "score": r["score"]} for r in rows]
    k, best, eu, n = run_mop(pairs)
    mix = best["mixture"]
    X, y = design(as_pcvector(pairs))
    u = np.zeros((len(mix["pis"]), X.shape[1]))
    for i, pri in enumerate(mix["priorities"]):
        w = np.maximum(np.asarray(pri, float), 1e-300)
        u[i] = np.log(w[:-1] / w[-1])
    phi = np.asarray(mix["inconsistencies"], float)
    pi = np.asarray(mix["pis"], float)
    gamma = e_gamma(X, y, u, phi, pi)

    order = np.argsort(-pi)
    pi_s, phi_s = pi[order], phi[order]
    u_s = np.hstack([u, np.zeros((u.shape[0], 1))])[order]
    gamma_s = gamma[:, order]

    out = {
        "n": int(n), "K": int(k), "bic": float(best["bic"]),
        "pi": pi_s.tolist(), "phi": phi_s.tolist(),
        "utilities": u_s.tolist(),
        "expected_utility": {T[i]: float(eu[i]) for i in range(len(T))},
        "dimensions": {},
        "overall": {"n": int(len(rows)), "mean_gamma": gamma_s.mean(axis=0).tolist(),
                     "state_mass": gamma_s.sum(axis=0).tolist()},
        "corpus_dim_share": {d: float(np.mean([r["dimension"] == d for r in rows])) for d in DIMS},
        "state_leaders": [T[int(np.argmax(u_s[j]))] for j in range(len(pi_s))],
    }
    for d in DIMS:
        idx = np.array([i for i, r in enumerate(rows) if r["dimension"] == d])
        g = gamma_s[idx]
        out["dimensions"][d] = {
            "n": int(len(idx)),
            "mean_gamma": g.mean(axis=0).tolist(),
            "share_of_state_mass": (g.sum(axis=0) / gamma_s.sum(axis=0)).tolist(),
        }

    path = result("responsibility.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(f"[responsibility]  n={n:,}  K={k}  BIC={best['bic']:,.1f}")
    print("  " + " ".join(f"{d:>22}" for d in ["dimension"]) + "    n   mean gamma on C1..C4")
    for d in DIMS:
        b = out["dimensions"][d]
        print(f"  {d:22s} {b['n']:5d}  " + " ".join(f"{v:6.3f}" for v in b["mean_gamma"]))
    print(f"  {'overall':22s} {len(rows):5d}  " + " ".join(f"{v:6.3f}" for v in out["overall"]["mean_gamma"]))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
