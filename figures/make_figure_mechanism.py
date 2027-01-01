"""Appendix figure for the exploratory teacher-coverage and equivalence analyses.

Reads results/numbers/numbers_mechanism.json (written by analysis/analysis_mechanism.py); reuses the
paper's figure style from make_figures.py (imported, not modified). Writes figures/fig_mechanism.{pdf,png}
(COLLAPSE_FIGURES overrides the directory).

Run from the repo root:  python figures/make_figure_mechanism.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_figures import COLOR, FULL, INK, LANGS, MARK, MUTED, SHORT, plt, save, upstream  # noqa: E402

plt.rcParams["svg.hashsalt"] = "mechanism"
plt.rcParams["pdf.compression"] = 6


def main():
    n = json.loads(upstream("numbers/numbers_mechanism.json").read_text())
    rows = n["transfers"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.05), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})

    # (a) first-step transfers: teacher relative rare coverage vs first erosion increment, Apertus 0.5B.
    ax = axes[0]
    for l in LANGS:
        pts = [r for r in rows if r["g"] == 0 and r["variety"] == l and r["model"] == "0.5B" and r["set"] == "primary"]
        ax.scatter([r["X"] for r in pts], [r["Y"] for r in pts], s=11, marker=MARK[l], color=COLOR[l],
                   edgecolor="white", linewidth=0.3, label=SHORT[l], zorder=3)
    ax.set_xlabel("teacher rare-type coverage (rel. to real)")
    ax.set_ylabel("first increment (mbit/byte)")
    ax.set_title("(a) 0.5B first steps, 13 teachers", loc="left", fontsize=7.5)
    ax.legend(loc="upper right", ncol=1, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.15, fontsize=7.0)
    ax.set_xlim(0.53, 0.97)

    # (b) share sweep: sw coverage and erosion by share.
    ax = axes[1]
    sw = n["share_sweep"]["runs"]
    for r in sw:
        ax.scatter(r["X_sw"], r["Y_sw"], s=13, marker=MARK["sw"], color=COLOR["sw"], edgecolor="white",
                   linewidth=0.3, zorder=3)
    labels = {}
    for r in sw:
        labels.setdefault(round(100 * r["share"]), []).append(r)
    offs = {2: (-0.004, 2.2), 5: (0.0, 1.3), 10: (0.006, 2.4), 30: (-0.019, -1.6)}
    for share, rs in labels.items():
        x = sum(r["X_sw"] for r in rs) / len(rs)
        y = sum(r["Y_sw"] for r in rs) / len(rs)
        dx, dy = offs[share]
        ax.text(x + dx, y + dy, f"{share}%", fontsize=7.0, color=INK, ha="center", va="bottom")
    ax.set_xlabel("sw teacher coverage (rel. to real)")
    ax.set_ylabel("sw gen-1 erosion (mbit/byte)")
    ax.set_title("(b) Swahili share sweep, 9 runs", loc="left", fontsize=7.5)
    ax.set_xlim(0.55, 0.78)
    ax.set_ylim(54, 94)

    # (c) TOST: 90% intervals of the per-byte slope multiple of English.
    ax = axes[2]
    cells = n["tost"]["cells"]
    order = [("0.5B", "s0"), ("0.5B", "s1"), ("1.5B", "s0"), ("1.5B", "s1")]
    ylab, y = [], 0
    for size, seed in order:
        for l, dy in (("hi", 0.17), ("bn", -0.17)):
            c = cells[f"{size}|{seed}|{l}"]
            ax.plot(c["ci90"], [y + dy] * 2, color=COLOR[l], lw=1.3, solid_capstyle="butt")
            ax.scatter([c["multiple"]], [y + dy], s=10, marker=MARK[l], color=COLOR[l], zorder=3,
                       edgecolor="white", linewidth=0.3, label=SHORT[l] if (size, seed) == order[0] else None)
        ylab.append(f"{size} {seed}")
        y -= 1
    for d, ls in ((0.15, ":"), (0.25, "--"), (0.5, "-")):
        for v in (1 - d, 1 + d):
            ax.axvline(v, color=MUTED, lw=0.5, ls=ls, zorder=1)
    ax.axvline(1, color=INK, lw=0.6, zorder=1)
    ax.set_yticks(range(0, -len(order), -1))
    ax.set_yticklabels(ylab)
    ax.grid(False)
    ax.set_xlim(0.45, 1.55)
    ax.set_xticks([0.5, 0.75, 0.85, 1, 1.15, 1.25, 1.5])
    ax.set_xticklabels(["0.5", ".75", "", "1", "", "1.25", "1.5"])
    ax.set_xlabel("per-byte multiple of en (90% CI)")
    ax.set_title("(c) Equivalence: margins ±.15/.25/.5", loc="left", fontsize=7.5)
    ax.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.1, fontsize=7.0)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_mechanism")


if __name__ == "__main__":
    main()
