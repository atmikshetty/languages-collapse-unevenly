"""Generate every figure in the paper in one unified style.

Reads only released result files (no GPU, no new runs):
  results/numbers/numbers_main.json, results/numbers/numbers_gpu.json
  results/derived/numbers.json, results/derived/extras.json

Run from the repo root (writes figures/*.pdf and figures/*.png; COLLAPSE_FIGURES overrides):
    python figures/make_figures.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _paths import DERIVED, upstream  # noqa: E402

HERE = Path(__file__).resolve().parent
FINAL_NUMS = upstream("numbers/numbers_main.json")
GPU_NUMS = upstream("numbers/numbers_gpu.json")  # Addendum D: matched-recipe 30M real control
OUT = Path(os.environ.get("COLLAPSE_FIGURES", HERE))

LANGS = ("en", "hi", "bn", "sw", "hi_latn")
NON_EN = LANGS[1:]
NAME = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "sw": "Swahili",
    "hi_latn": "rom. Hindi",
}
SHORT = {
    "en": "en",
    "hi": "hi",
    "bn": "bn",
    "sw": "sw",
    "hi_latn": "hi-Latn",
}
# Colorblind-safe semantic palette: warm/high-salience for low-exposure varieties (sw, hi-Latn),
# cool/neutral for high-exposure varieties (en, hi, bn). Shape redundantly encodes variety.
COLOR = {
    "en": "#4d4d4d",
    "hi": "#2a78d6",
    "bn": "#179e6c",
    "sw": "#e69f00",
    "hi_latn": "#d1432b",
}
MARK = {"en": "o", "hi": "s", "bn": "D", "sw": "^", "hi_latn": "v"}
INK, MUTED, GRID, BAND = "#1a1a1a", "#666666", "#e5e5e5", "#f4f5f7"
COL, FULL = 3.05, 6.30  # ACL column and text widths (inches)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "lines.linewidth": 1.25,
    "lines.markersize": 3.8,
})


def rd(p: Path):
    return json.loads(Path(p).read_text())


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})  # reproducible bytes
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def spread(ys, gap: float, lo: float | None = None):
    """Separate label y-coordinates by at least `gap` while preserving order."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for _ in range(300):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            d = out[b] - out[a]
            if d < gap:
                shift = (gap - d) / 2.0
                out[a] -= shift
                out[b] += shift
                moved = True
        if lo is not None and out[order[0]] < lo:
            out[order[0]] = lo
            moved = True
        if not moved:
            break
    return out


def fig_headline(n):
    """Figure 1: per-byte tail erosion over 5 generations, both sizes, both seeds, with Gen-1 callout."""
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.60), sharex=True)
    fig.subplots_adjust(hspace=0.22, right=0.73)

    for idx, (ax, size) in enumerate(zip(axes, ("1.5B", "0.5B"))):
        ends, mult = {}, {}
        for seed, ls in (("s0", "-"), ("s1", (0, (2.4, 1.4)))):
            r = n["phase1"][f"{size}|{seed}"]["tail|bits/byte"]
            for l in LANGS:
                ys = [0.0] + [1000.0 * v for v in r[l]["erosion_by_generation"]]
                hi_vis = l in ("sw", "hi_latn")
                lw = (1.55 if hi_vis else 1.1) if seed == "s0" else (1.0 if hi_vis else 0.8)
                ax.plot(
                    range(6),
                    ys,
                    ls=ls,
                    color=COLOR[l],
                    lw=lw,
                    marker=MARK[l] if seed == "s0" else None,
                    ms=3.7 if hi_vis else 3.1,
                    mec="white",
                    mew=0.4,
                    zorder=4 if hi_vis else 2,
                )
                if seed == "s0":
                    ends[l] = ys[-1]
                    mult[l] = r[l].get("multiple_of_en", 1.0)

        top = max(ends.values())
        ypos = spread([ends[l] for l in LANGS], 0.088 * top, lo=0.03 * top)
        for l, y in zip(LANGS, ypos):
            m_str = f"{mult[l]:.1f}$\\times$" if l != "en" else "1$\\times$"
            txt = f"{SHORT[l]}  {m_str}"
            fw = "bold" if l in ("sw", "hi_latn") else "normal"
            ax.annotate(
                txt,
                (5.0, ends[l]),
                xytext=(5.18, y),
                textcoords="data",
                va="center",
                ha="left",
                fontsize=6.9,
                fontweight=fw,
                color=COLOR[l] if l in ("sw", "hi_latn") else INK,
                annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=COLOR[l], lw=0.75, shrinkA=0, shrinkB=1.5),
            )

        if size == "1.5B":
            ax.axvspan(0.84, 1.16, color=BAND, zorder=0)
            ax.annotate(
                "gen 1: hi-Latn 9.2$\\times$,\nsw 6.5$\\times$",
                xy=(1.04, 38.5),
                xytext=(2.0, 93.0),
                fontsize=7.0,
                color="#444444",
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.65, connectionstyle="arc3,rad=0.12"),
            )

        ax.set_xlim(-0.08, 5.08)
        ax.set_ylim(0, top * 1.11)
        ax.set_title(f"Apertus {size}", loc="left", fontsize=8.0, fontweight="bold", pad=3)
        ax.set_ylabel("tail erosion (milli-bits/byte)")

    axes[1].set_xlabel("generation of recursive training")
    axes[1].set_xticks(range(6))
    axes[0].plot([], [], "-", color=MUTED, lw=1.3, label="seed 0")
    axes[0].plot([], [], ls=(0, (2.4, 1.4)), color=MUTED, lw=0.9, label="seed 1")
    axes[0].legend(loc="upper left", handlelength=2.0, borderaxespad=0.15, fontsize=6.6)
    save(fig, "fig_headline")


def fig_interventions(n):
    """Figure 2: Generation-1 erosion (0.5B) under native recipe and four interventions."""
    iv = n["phase2"]["interventions"]
    arms = [
        ("native", "native recipe", "#1a1a1a", "o"),
        ("cap fix", "cap fix (cap 1536, no forced end)", "#2a78d6", "s"),
        ("anchored stop", "cap fix, 2nd sampler", "#7fb2ea", "D"),
        ("2x LR", r"2$\times$ learning rate", "#d1432b", "^"),
        ("4x batch, 2x LR", r"4$\times$ batch, 2$\times$ learning rate", "#f09d8b", "v"),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.25))
    en_native = iv["native"]["en"]["mbits_per_byte"]
    ax.axhline(en_native, color=COLOR["en"], lw=0.75, ls=":", zorder=1)
    ax.text(4.46, en_native + 1.8, "en native", fontsize=6.2, color=MUTED, ha="right", va="bottom")

    w = 0.145
    for k, (key, lab, col, mk) in enumerate(arms):
        for i, l in enumerate(LANGS):
            d = iv[key][l]
            x = i + (k - 2) * w
            ax.errorbar(
                x,
                d["mbits_per_byte"],
                yerr=[[d["mbits_per_byte"] - d["ci95"][0]], [d["ci95"][1] - d["mbits_per_byte"]]],
                fmt=mk,
                color=col,
                ms=3.6,
                mec="white",
                mew=0.3,
                elinewidth=0.85,
                capsize=0,
                label=lab if i == 0 else None,
                zorder=3,
            )

    for i in range(1, len(LANGS)):
        ax.axvline(i - 0.5, color=GRID, lw=0.5)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([NAME[l] for l in LANGS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.52, 4.52)
    ax.set_ylim(0, 108)
    ax.set_ylabel("tail erosion (milli-bits/byte)")
    ax.legend(loc="upper left", ncol=1, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.22, fontsize=6.5)
    save(fig, "fig_interventions")


def fig_data_value(n):
    """Figure 3: Share sweep (erosion + loss levels with gap arrows) and equal-budget test."""
    p2 = n["phase2"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.15), gridspec_kw={"width_ratios": [1.05, 1.05, 1.12]})
    fig.subplots_adjust(wspace=0.40)
    shares = [("0.02", 2), ("0.05", 5), ("0.1", 10), ("0.3", 30)]

    # (a) Share sweep: erosion
    ax = axes[0]
    sw = p2["share_sweep_mbits_per_byte"]
    for l in ("hi_latn", "sw", "en"):
        xs = [x for _, x in shares]
        vals = [sw[l][f"s0|{k}"] for k, _ in shares]
        ax.errorbar(
            xs,
            [v[0] for v in vals],
            yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
            fmt="-",
            marker=MARK[l],
            color=COLOR[l],
            ms=3.8,
            mec="white",
            mew=0.4,
            elinewidth=0.8,
            zorder=3,
        )
        for k, x in (("0.02", 2), ("0.3", 30)):
            v = sw[l][f"s1|{k}"]
            ax.plot(x + 1.05, v[0], marker=MARK[l], mfc="white", mec=COLOR[l], mew=0.9, ms=3.8, ls="none", zorder=4)

    ax.text(16, 100.5, "rom. Hindi", fontsize=6.8, color=COLOR["hi_latn"], fontweight="bold", ha="center")
    ax.text(18, 63.0, "Swahili", fontsize=6.8, color=COLOR["sw"], fontweight="bold", ha="center")
    ax.text(16, 30.5, "English", fontsize=6.8, color=INK, ha="center")
    ax.set_xlabel("Swahili share of mix (%)")
    ax.set_ylabel("tail erosion (milli-bits/byte)")
    ax.set_xlim(-0.5, 33.5)
    ax.set_ylim(0, 112)
    ax.set_xticks([2, 5, 10, 30])
    ax.set_title("(a) Share sweep: erosion", loc="left", fontsize=7.6, fontweight="bold", pad=3)
    ax.plot([], [], marker="o", mfc="white", mec=MUTED, ls="none", ms=3.8, label="seed 1")
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.30), handletextpad=0.1, borderaxespad=0, fontsize=6.5)

    # (b) Share sweep: Swahili loss levels with vertical gap arrows
    ax = axes[1]
    lv = p2["share_levels_sw"]
    xs = [x for _, x in shares]
    ya = [lv["A"][k] for k, _ in shares]
    yr = [lv["R"][k] for k, _ in shares]
    ax.plot(xs, ya, "-", marker="^", color=COLOR["sw"], ms=3.8, mec="white", mew=0.4, lw=1.4, zorder=3)
    ax.plot(xs, yr, "-", marker="^", color=MUTED, ms=3.8, mec="white", mew=0.4, lw=1.4, zorder=3)
    ax.fill_between(xs, yr, ya, color=COLOR["sw"], alpha=0.09, zorder=1)

    # Vertical gap arrows at 2% and 30%
    for x, y_lo, y_hi, lbl, dx_txt, ha in (
        (2, yr[0], ya[0], "60", 1.5, "left"),
        (30, yr[3], ya[3], "88", -1.4, "right"),
    ):
        ax.annotate(
            "",
            xy=(x, y_hi - 0.004),
            xytext=(x, y_lo + 0.004),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7),
            zorder=4,
        )
        ax.text(x + dx_txt, 0.5 * (y_lo + y_hi), lbl, fontsize=6.4, color=INK, va="center", ha=ha)

    ax.text(11.5, ya[2] + 0.014, "synthetic (A)", fontsize=6.7, color=COLOR["sw"], fontweight="bold")
    ax.text(6.5, yr[3] + 0.005, "real control (R)", fontsize=6.7, color=MUTED, fontweight="bold")
    ax.annotate(f"$-${1000 * (ya[0] - ya[3]):.0f}", (30, ya[3]), xytext=(31.2, ya[3]), fontsize=6.7, color=COLOR["sw"], va="center")
    ax.annotate(f"$-${1000 * (yr[0] - yr[3]):.0f}", (30, yr[3]), xytext=(31.2, yr[3]), fontsize=6.7, color=MUTED, va="center")
    ax.set_xlim(-0.5, 37.5)
    ax.set_ylim(1.70, 1.872)
    ax.set_xticks([2, 5, 10, 30])
    ax.set_xlabel("Swahili share of mix (%)")
    ax.set_ylabel("Swahili tail loss (bits/byte)")
    ax.set_title("(b) Share sweep: loss levels", loc="left", fontsize=7.6, fontweight="bold", pad=3)

    # (c) Equal-budget test (30M vs 120M)
    ax = axes[2]
    # Both 30M and 120M points use a real control with the same batch and LR as the synthetic arm (Addendum D).
    gpu = json.loads(GPU_NUMS.read_text())["D"]["languages"]
    eq = {}
    for l in LANGS:
        amr = gpu[l]["A_minus_R_bpb"]
        eq[l] = {"y0": 1000 * amr["30M"]["estimate"], "y1": 1000 * amr["120M"]["estimate"],
                 "ci_30M": [1000 * c for c in amr["30M"]["ci"]], "ci_120M": [1000 * c for c in amr["120M"]["ci"]]}
    en_120 = eq["en"]["y1"]
    ends = {}
    for l in LANGS:
        d = eq[l]
        y0, y1 = d["y0"], d["y1"]
        dx = {"sw": -0.025, "hi_latn": 0.025}.get(l, 0.0)
        hi_vis = l in ("sw", "hi_latn")
        ax.errorbar(
            [0 + dx, 1 + dx],
            [y0, y1],
            yerr=[[y0 - d["ci_30M"][0], y1 - d["ci_120M"][0]], [d["ci_30M"][1] - y0, d["ci_120M"][1] - y1]],
            fmt="-",
            marker=MARK[l],
            color=COLOR[l],
            lw=1.5 if hi_vis else 1.1,
            ms=3.8 if hi_vis else 3.3,
            mec="white",
            mew=0.4,
            elinewidth=0.8,
            zorder=4 if hi_vis else 2,
        )
        ends[l] = y1

    ypos = spread([ends[l] for l in LANGS], 12.5, lo=10.0)
    for l, y in zip(LANGS, ypos):
        ratio = ends[l] / en_120
        lbl = f"{SHORT[l]} {ratio:.1f}$\\times$" if l in ("sw", "hi_latn") else SHORT[l]
        fw = "bold" if l in ("sw", "hi_latn") else "normal"
        ax.annotate(
            lbl,
            (1.025 if l == "hi_latn" else (0.975 if l == "sw" else 1.0), ends[l]),
            xytext=(1.13, y),
            fontsize=6.7,
            fontweight=fw,
            va="center",
            color=COLOR[l] if l in ("sw", "hi_latn") else INK,
            arrowprops=dict(arrowstyle="-", color=COLOR[l], lw=0.75, shrinkA=0, shrinkB=2),
        )
    ax.set_xlim(-0.16, 1.66)
    ax.set_ylim(0, 156)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["30M", "120M"])
    ax.set_xlabel("token budget (both arms)")
    ax.set_ylabel("tail erosion (milli-bits/byte)")
    ax.set_title("(c) Equal-budget test", loc="left", fontsize=7.6, fontweight="bold", pad=3)
    save(fig, "fig_data_value")


def fig_exposure(n):
    """Figure 4: Erosion and teacher rare-word survival vs FineWeb-2 size."""
    words = n["exposure"]["fineweb2_words"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.30))
    fig.subplots_adjust(wspace=0.44, top=0.81)
    sizes = (("1.5B", True), ("0.5B", False))

    def scatter(ax, getter, ci=None):
        ax.axvspan(5e7, 1e9, color=BAND, zorder=0)  # matches the "<1B words" label and the caption
        for size, filled in sizes:
            for seed, dx in (("s0", 0.92), ("s1", 1.09)):
                for l in NON_EN:
                    y = getter(size, seed, l)
                    x = words[l] * dx
                    if ci is not None:
                        lo, hi = ci(size, seed, l)
                        ax.plot([x, x], [lo, hi], color=COLOR[l], lw=0.75, zorder=2)
                    ax.plot(
                        x,
                        y,
                        marker=MARK[l],
                        ms=4.3,
                        ls="none",
                        zorder=3,
                        mfc=COLOR[l] if filled else "white",
                        mec=COLOR[l],
                        mew=0.95,
                    )
        ax.set_xscale("log")
        ax.set_xlim(5e7, 2.5e10)
        ax.set_xticks([1e8, 1e9, 1e10])
        ax.minorticks_off()
        ax.set_xlabel("FineWeb-2 size (words)")

    p1, bb, rs = n["phase1"], n["belebele_multiple_of_en"], n["rare_survival_rel"]

    ax = axes[0]
    scatter(
        ax,
        lambda s, sd, l: p1[f"{s}|{sd}"]["tail|bits/byte"][l]["multiple_of_en"],
        lambda s, sd, l: p1[f"{s}|{sd}"]["tail|bits/byte"][l]["multiple_of_en_ci95"],
    )
    ax.axhline(1.0, color=COLOR["en"], lw=0.8, ls=":")
    ax.text(5.8e7, 1.12, "English (1$\\times$)", fontsize=6.4, ha="left", va="bottom", color=INK)
    ax.text(3.6e8, 7.08, "<1B words", fontsize=6.2, color=MUTED, ha="center")
    ax.text(7.2e9, 7.08, ">6B words", fontsize=6.2, color=MUTED, ha="center")
    ax.set_ylabel(r"erosion slope ($\times$ English)")
    ax.set_ylim(0, 7.65)
    ax.set_title("(a) Held-out tail, per byte", loc="left", fontsize=7.6, fontweight="bold", pad=3)

    ax = axes[1]
    scatter(ax, lambda s, sd, l: bb[f"{s}|{sd}"][l])
    ax.axhline(1.0, color=COLOR["en"], lw=0.8, ls=":")
    ax.text(5.8e7, 1.25, "English (1$\\times$)", fontsize=6.4, ha="left", va="bottom", color=INK)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel(r"erosion slope ($\times$ English)")
    ax.set_ylim(0, 15.6)
    ax.set_title("(b) Parallel Belebele passages", loc="left", fontsize=7.6, fontweight="bold", pad=3)

    ax = axes[2]
    scatter(ax, lambda s, sd, l: rs[f"{s}|{sd}"][0][l])
    for size in ("1.5B", "0.5B"):
        en = np.mean([rs[f"{size}|{sd}"][0]["en"] for sd in ("s0", "s1")])
        ax.axhline(en, color=COLOR["en"], lw=0.8, ls=":")
    ax.text(5.8e7, 0.916, "English (both sizes)", fontsize=6.4, ha="left", va="bottom", color=INK)
    ax.set_ylim(0.52, 0.97)
    ax.set_ylabel("rare-word survival (synth / real)")
    ax.set_title("(c) Gen-0 teacher samples", loc="left", fontsize=7.6, fontweight="bold", pad=3)

    label_words = {"hi_latn": "0.10B", "sw": "0.57B", "bn": "6.2B", "hi": "11.2B"}
    handles = [
        plt.Line2D([], [], marker=MARK[l], color=COLOR[l], ls="none", ms=4.5, label=f"{NAME[l]} ({label_words[l]})")
        for l in ("hi_latn", "sw", "bn", "hi")
    ]
    handles += [
        plt.Line2D([], [], marker="o", mfc=MUTED, mec=MUTED, ls="none", ms=4.2, label="1.5B"),
        plt.Line2D([], [], marker="o", mfc="white", mec=MUTED, ls="none", ms=4.2, label="0.5B (2 seeds each)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=6,
        handletextpad=0.12,
        columnspacing=0.95,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=6.7,
        borderaxespad=0,
    )
    save(fig, "fig_exposure")


def fig_rates_abs(n):
    """Appendix Figure: Absolute per-byte erosion slopes (both sizes, both seeds) in unified style."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.05))
    fig.subplots_adjust(wspace=0.28, bottom=0.22)
    for ax, size in zip(axes, ("0.5B", "1.5B")):
        for seed, dx, filled in (("s0", -0.14, True), ("s1", 0.14, False)):
            r = n["phase1"][f"{size}|{seed}"]["tail|bits/byte"]
            for i, l in enumerate(LANGS):
                val = 1000.0 * r[l]["slope"]
                lo, hi = [1000.0 * x for x in r[l]["slope_ci95"]]
                ax.errorbar(
                    i + dx,
                    val,
                    yerr=[[val - lo], [hi - val]],
                    fmt=MARK[l],
                    color=COLOR[l],
                    mfc=COLOR[l] if filled else "white",
                    ms=4.0,
                    mew=0.9,
                    elinewidth=0.85,
                    capsize=1.8,
                    zorder=3,
                )
        s0 = n["phase1"][f"{size}|s0"]["tail|bits/byte"]
        sw_m = s0["sw"]["multiple_of_en"]
        hl_m = s0["hi_latn"]["multiple_of_en"]
        ax.set_title(
            f"Apertus {size}   (sw/en: {sw_m:.2f}$\\times$; hi-Latn/en: {hl_m:.2f}$\\times$)",
            loc="left",
            fontsize=7.6,
            fontweight="bold",
            pad=4,
        )
        ax.set_xticks(range(len(LANGS)))
        ax.set_xticklabels([SHORT[l] for l in LANGS])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("erosion slope (milli-bits/byte/gen)")

    handles = [
        plt.Line2D([], [], marker="o", mfc=MUTED, mec=MUTED, ls="none", ms=4.2, label="seed 0"),
        plt.Line2D([], [], marker="o", mfc="white", mec=MUTED, ls="none", ms=4.2, label="seed 1"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01), fontsize=6.9, handletextpad=0.2)
    save(fig, "fig_rates_abs")


def fig_units_gen1():
    """Appendix Figure: Generation-1 erosion at 0.5B across 3 seeds in 3 units."""
    num = rd(DERIVED / "numbers.json")["native_gen1"]
    panels = (
        ("relative_erosion|bits/byte", "relative erosion (%)", 100.0),
        ("erosion|bits/character", "erosion (milli-bits/char)", 1000.0),
        ("erosion|bits/byte", "erosion (milli-bits/byte)", 1000.0),
    )
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.90))
    fig.subplots_adjust(wspace=0.38)
    for ax, (key, ylab, scale) in zip(axes, panels):
        for i, l in enumerate(LANGS):
            for j, (e, lo, hi) in enumerate(num[key][l]):
                ax.errorbar(
                    i + (j - 1) * 0.2,
                    e * scale,
                    yerr=[[(e - lo) * scale], [(hi - e) * scale]],
                    fmt=MARK[l],
                    ms=3.6,
                    color=COLOR[l],
                    mec="white",
                    mew=0.3,
                    elinewidth=0.8,
                )
        ax.set_xticks(range(len(LANGS)))
        ax.set_xticklabels([SHORT[l] for l in LANGS])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=0)
    save(fig, "fig_units_gen1")


def fig_curvature():
    """Appendix Figure: Within-variety Spearman(Hessian trace, erosion), raw vs partial."""
    cv = rd(DERIVED / "extras.json")["curvature_partial"]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    for i, l in enumerate(LANGS):
        o = cv[l]
        for dx, v, ci, filled in (
            (-0.13, o["spearman"], o["spearman_ci95"], True),
            (0.13, o["partial_spearman_ctrl_gen0nll_length"], o["partial_ci95"], False),
        ):
            ax.errorbar(
                i + dx,
                v,
                yerr=[[v - ci[0]], [ci[1] - v]],
                fmt=MARK[l],
                ms=4.0,
                color=COLOR[l],
                mfc=COLOR[l] if filled else "white",
                mew=0.9,
                elinewidth=0.85,
            )
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([NAME[l] for l in LANGS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-0.05, 0.76)
    ax.set_ylabel("Spearman(Hessian trace, erosion)")
    ax.plot([], [], marker="o", color=MUTED, ls="none", ms=4.0, label="raw")
    ax.plot([], [], marker="o", mfc="white", mec=MUTED, ls="none", ms=4.0, label="partial (gen-0 loss, length removed)")
    ax.legend(loc="upper center", ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0, fontsize=6.4)
    save(fig, "fig_curvature")


def fig_rare_survival(n):
    """Appendix Figure: Rare-word survival of samples across generations 0-4."""
    rs = n["rare_survival_rel"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True)
    fig.subplots_adjust(wspace=0.08, right=0.79)
    for ax, size in zip(axes, ("1.5B", "0.5B")):
        for seed, ls in (("s0", "-"), ("s1", (0, (2.4, 1.4)))):
            rows = rs[f"{size}|{seed}"]
            for l in LANGS:
                pts = [(g, r[l]) for g, r in enumerate(rows) if r and r.get(l) is not None]
                ax.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    ls=ls,
                    color=COLOR[l],
                    marker=MARK[l] if seed == "s0" else None,
                    ms=3.2,
                    mec="white",
                    mew=0.3,
                    lw=1.15 if seed == "s0" else 0.85,
                )
        ax.set_title(f"Apertus {size}", loc="left", fontsize=7.6, fontweight="bold", pad=3)
        ax.set_xticks(range(5))
    fig.supxlabel("generation that wrote the text", fontsize=7.5, y=-0.06)
    axes[0].set_ylabel("rare-word survival\n(synthetic / real)")
    last = rs["0.5B|s0"][-1]
    ypos = spread([last[l] for l in LANGS], 0.04)
    for l, y in zip(LANGS, ypos):
        axes[1].annotate(
            SHORT[l],
            (4, last[l]),
            xytext=(4.32, y),
            fontsize=6.5,
            va="center",
            color=COLOR[l] if l in ("sw", "hi_latn") else INK,
            fontweight="bold" if l in ("sw", "hi_latn") else "normal",
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=COLOR[l], lw=0.7, shrinkA=0, shrinkB=1.5),
        )
    axes[1].set_xlim(-0.2, 4.2)
    save(fig, "fig_rare_survival")


def main():
    n = rd(FINAL_NUMS)
    fig_headline(n)
    fig_interventions(n)
    fig_data_value(n)
    fig_exposure(n)
    fig_rates_abs(n)
    fig_units_gen1()
    fig_curvature()
    fig_rare_survival(n)
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
