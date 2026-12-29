"""Figure 1: what the dispersion restriction costs (the separability phase diagram).

Eight ground truths, each fitted twice by the same estimator with the same
prior: once with ``phi_p`` free, once with ``phi_p = 1``.  The truth is either a
single preference executed at dispersion ``phi`` (which overdisperses the
judgments without any heterogeneity of preference) or two preferences
``delta`` apart executed precisely.

Colour encodes the direction of the error, not only its size: a cell is blue
when the true count is the modal choice, amber when the fit splits into extra
components, red when it collapses to fewer.  Each direction also carries its own
hatch, so the three remain distinguishable in grayscale.  The number in the cell
is the share of replicates that select the true count.

Reads ``experiments/results/separability.json`` directly so that no number is
transcribed by hand.

Run from the project root:
    python experiments/figures/separability.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RESULTS = PROJECT / "experiments" / "results" / "separability.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "hatch.linewidth": 0.5,
})

INK = "#1F3B73"      # recovered -- the same ink as the other figures
OVER = "#C8871F"     # splits into components that do not exist
UNDER = "#9C4A50"    # collapses two preferences into one
WHITE = "#FFFFFF"


def _mix(base, t):
    """Blend ``base`` towards white by ``1 - t``."""
    b = [int(base[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(1 - t * (1 - c) for c in b)


def _cell_style(cell, mode):
    hit = cell[f"hit_{mode}"]
    over = cell[f"over_{mode}"]
    under = cell[f"under_{mode}"]
    if hit >= over and hit >= under:
        base, t, hatch = INK, hit, None
    elif over >= under:
        base, t, hatch = OVER, over, "//"
    else:
        base, t, hatch = UNDER, under, "xx"
    face = _mix(base, t)
    # Ink flips on luminance, not on the mixture weight: the same weight on a
    # pale amber and on the deep navy needs different contrast.
    lum = 0.2126 * face[0] + 0.7152 * face[1] + 0.0722 * face[2]
    return face, ("#1F1F1F" if lum > 0.52 else WHITE), hatch


def main():
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    cells = d["cells"]
    singles = [c for c in cells if c["truth"] == "single"]
    pairs = [c for c in cells if c["truth"] == "pair"]

    # Column geometry: four single-preference cells, a gap, four pair cells.
    gap = 0.28
    xs = [i for i in range(4)] + [4 + gap + i for i in range(4)]
    width = 0.92

    fig = plt.figure(figsize=(5.35, 1.62))
    ax = fig.add_axes([0.135, 0.315, 0.855, 0.335])
    ax.set_xlim(-0.06, xs[-1] + width + 0.06)
    ax.set_ylim(0, 2)
    ax.axis("off")

    for row, mode in enumerate(("free", "one")):
        y = 1 - row
        for x, cell in zip(xs, singles + pairs):
            face, ink, hatch = _cell_style(cell, mode)
            ax.add_patch(Rectangle((x, y), width, 0.88, facecolor=face,
                                   edgecolor="none", zorder=2))
            if hatch:
                # Hatch in a second, translucent patch so that it marks the
                # direction without competing with the number on top of it.
                ax.add_patch(Rectangle((x, y), width, 0.88, facecolor="none",
                                       edgecolor=ink, linewidth=0, hatch=hatch,
                                       alpha=0.65, zorder=2.1))
            ax.text(x + width / 2, y + 0.44, f"{cell[f'hit_{mode}'] * 100:.0f}",
                    ha="center", va="center", color=ink,
                    fontsize=7.2, zorder=3,
                    path_effects=[pe.withStroke(linewidth=1.7, foreground=face)])

    # Row labels.
    ax.text(-0.14, 1.44, "Free $\\phi_p$", ha="right", va="center",
            fontsize=7.2, color="#1A1A1A")
    ax.text(-0.14, 0.44, "$\\phi_p\\equiv 1$", ha="right", va="center",
            fontsize=7.2, color="#1A1A1A")

    # Column labels.
    for x, cell in zip(xs, singles + pairs):
        lab = (f"${cell['phi']:g}$" if cell["truth"] == "single"
               else f"${cell['phi']:g}/{cell['delta']:g}$")
        ax.text(x + width / 2, -0.10, lab, ha="center", va="top", fontsize=6.9,
                color="#1A1A1A")

    # Group headings.
    mid_a = (xs[0] + xs[3] + width) / 2
    mid_b = (xs[4] + xs[7] + width) / 2
    for mid, text in ((mid_a, "One preference, $\\mathcal{P}=1$"),
                      (mid_b, "Two preferences, $\\mathcal{P}=2$")):
        ax.text(mid, 2.12, text, ha="center", va="bottom", fontsize=7.0,
                color="#1A1A1A")

    # Axis variable notes, under each group.
    ax.text(mid_a, -0.40, "dispersion $\\phi$", ha="center", va="top",
            fontsize=6.7, color="#555555")
    ax.text(mid_b, -0.40, "dispersion $\\phi$ / separation $\\delta$",
            ha="center", va="top", fontsize=6.7, color="#555555")

    # Legend, on its own line above the headings.
    entries = ((INK, None, "recovers the true count"),
               (OVER, "//", "splits into extra components"),
               (UNDER, "xx", "collapses to fewer components"))
    handles = [Rectangle((0, 0), 1, 1, facecolor=_mix(c, 0.72), edgecolor=c,
                         linewidth=0, hatch=h) for c, h, _ in entries]
    fig.legend(handles, [t for _, _, t in entries], loc="upper center",
               bbox_to_anchor=(0.545, 0.94), ncol=3, frameon=False,
               fontsize=6.6, handlelength=1.9, handleheight=1.15,
               columnspacing=1.7, handletextpad=0.6)

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    for fmt in ("pdf", "png", "svg"):
        path = out / f"separability.{fmt}"
        kw = {} if fmt == "svg" else {"metadata": {"CreationDate": None}}
        fig.savefig(path, dpi=300, bbox_inches="tight", **kw)
        print(f"  saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()