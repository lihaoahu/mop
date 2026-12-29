"""Figure 3: dimension composition of each preference state.

Stacked shares of each state's responsibility mass over the seven evaluation
dimensions, against the dimension mix of the whole corpus.  Reads only
``experiments/results/responsibility.json`` so that no number is transcribed
by hand.

Run from the project root:
    python experiments/figures/composition.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

d = json.loads((PROJECT / "experiments" / "results" / "responsibility.json").read_text(encoding="utf-8"))
DIMS = ["cost", "driving_experience", "range", "refueling_convenience", "reliability", "policy", "other"]
LAB = {"cost": "Cost", "driving_experience": "Driving experience", "range": "Range",
       "refueling_convenience": "Refueling convenience", "reliability": "Reliability",
       "policy": "Policy", "other": "Other"}
COL = {"cost": "#1F3E63", "driving_experience": "#2E6CB0", "range": "#9DC3E6",
       "refueling_convenience": "#6B5A1E", "reliability": "#B58B1F",
       "policy": "#C55A11", "other": "#A6A6A6"}
pi = d["pi"]; K = len(pi)
leaders = d["state_leaders"]


def state_label(j):
    p = pi[j]
    if leaders[j] == "燃油":
        if j == K - 1 and K == 4:
            return f"C{j+1}, internal-combustion first, plug-in hybrid second ($\\pi$={p:.3f})"
        return f"C{j+1}, internal-combustion first ($\\pi$={p:.3f})"
    if leaders[j] == "纯电":
        return f"C{j+1}, battery-electric first ($\\pi$={p:.3f})"
    if leaders[j] == "增程":
        return f"C{j+1}, range-extended first ($\\pi$={p:.3f})"
    return f"C{j+1} ($\\pi$={p:.3f})"


rows = ["Corpus"] + [state_label(j) for j in range(K)]
shares = []
shares.append([d["corpus_dim_share"][k] for k in DIMS])
for j in range(K):
    shares.append([d["dimensions"][k]["share_of_state_mass"][j] for k in DIMS])

fig, ax = plt.subplots(figsize=(11.2, 4.1), dpi=200)
ys = np.arange(len(rows))[::-1]
left = np.zeros(len(rows))
for k, dim in enumerate(DIMS):
    vals = np.array([r[k] for r in shares]) * 100
    bars = ax.barh(ys, vals, left=left, height=0.62, color=COL[dim], edgecolor="white", linewidth=0.6, label=LAB[dim])
    for y, v, l in zip(ys, vals, left):
        if v >= 5:
            ax.text(l + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7.2, color="white" if dim != "range" else "#1f2937")
    left += vals
ax.set_yticks(ys); ax.set_yticklabels(rows, fontsize=9.3)
ax.set_xlim(0, 100); ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("Share of the state's responsibility mass", fontsize=9.6)
ax.tick_params(axis="x", labelsize=8.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="x", color="#dddddd", linewidth=0.5)
ax.set_axisbelow(True)
handles, labels = ax.get_legend_handles_labels()
# order legend as old: 4 columns, 2 rows: Cost, Driving, Range, Reliability / Refueling, Policy, Other
order = ["cost", "driving_experience", "range", "refueling_convenience", "reliability", "policy", "other"]
h2 = [handles[DIMS.index(k)] for k in order]; l2 = [labels[DIMS.index(k)] for k in order]
ax.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=4, frameon=False, fontsize=8.8, handlelength=1.2, columnspacing=1.0)
fig.tight_layout()
out = HERE / "out"
out.mkdir(exist_ok=True)
fig.savefig(out / "state_composition.pdf", bbox_inches="tight", facecolor="white")
fig.savefig(out / "state_composition.png", bbox_inches="tight", facecolor="white", dpi=200)
print("written:", out / "state_composition.pdf")