"""Equal-budget comparison for the 120M intervention (CPU only).

Tail erosion (bits/byte, nats/token, relative) of:
  native   = A30 (native)        - R30 (native)
  fixed30m = A30 (4x batch/2xLR) - R30 (native)        [as in the draft]
  fresh120 = A120 (4x batch/2xLR)- R30 (native)        [as in the draft]
  equal    = A120 (4x batch/2xLR)- R120 (same recipe, 120M fresh real)   [new control]
plus R120 - R30 (how much 4x real data helps the control). Paired document bootstrap.
Writes results/derived/r120m.json.  Run: python analysis/r120m_compare.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import HELDOUT, RUNS, output  # noqa: E402
from scripts.phase2_analyze import paired_summary  # noqa: E402

V = RUNS
LANGS = ("en", "hi", "bn", "sw", "hi_latn")
EV = {
    "A30": V / "p2gate-native-v1/apertus-0.5b/P2_A-s0/gen1/eval.json",
    "R30": V / "p2gate-native-v1/apertus-0.5b/P2_R-s0/gen1/eval.json",
    "A30b4": V / "p2gate-b4eta2-fixed30m-v1/apertus-0.5b/P2_B4E2-s0/gen1/eval.json",
    "A120": V / "p2gate-b4eta2-fresh120m-v1/apertus-0.5b/P2_B4E2_120M-s0/gen1/eval.json",
    "R120": V / "p2gate-r120m-v1/apertus-0.5b/P2_R_120M-s0/gen1/eval.json",
}
PAIRS = {"native": ("A30", "R30"), "fixed30m": ("A30b4", "R30"), "fresh120_vsR30": ("A120", "R30"),
         "equal_budget_120": ("A120", "R120"), "R120_minus_R30": ("R120", "R30")}


def main():
    ev = {k: json.load(open(p)) for k, p in EV.items()}
    out = {}
    for lang in LANGS:
        z = np.load(HELDOUT / f"{lang}.npz")
        tail = np.asarray(ev["R30"][lang]["tail"], bool)
        for name, (x, y) in PAIRS.items():
            a, r = ev[x][lang], ev[y][lang]
            res = {}
            for unit, den, scale in (("nats/token", np.asarray(a["doc_n"], float), 1.0),
                                     ("bits/byte", z["n_bytes"].astype(float), 1 / np.log(2))):
                s = paired_summary(a, r, den, tail, scale=scale, n_boot=2000, seed=7)
                res[unit] = {k: s[k] for k in ("erosion", "relative_erosion", "level", "reference_level")}
            out.setdefault(lang, {})[name] = res
    json.dump(out, open(output("derived/r120m.json"), "w"), indent=1)
    for lang in LANGS:
        row = []
        for name in PAIRS:
            e = out[lang][name]["bits/byte"]["erosion"]
            row.append(f"{name}={1000*e['estimate']:.1f}[{1000*e['ci95'][0]:.1f},{1000*e['ci95'][1]:.1f}]")
        print(lang, " ".join(row))
    for lang in LANGS:
        print(lang, "rel", {n: round(100 * out[lang][n]["bits/byte"]["relative_erosion"]["estimate"], 2) for n in PAIRS})


if __name__ == "__main__":
    main()
