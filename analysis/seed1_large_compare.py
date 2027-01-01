"""Compare the second 1.5B seed (p2seed-large-v1, seed 1) with seed 0 (large). CPU only.

Tail-erosion slopes of A vs R per generation in nats/token and bits/byte, multiples of English,
and Belebele slope multiples (same formula as phase1_belebele.py). Writes results/derived/seed1_large.json.

    python analysis/seed1_large_compare.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import AUDIT, HELDOUT, RUNS, output  # noqa: E402
from collapse.config import LANGS  # noqa: E402
from collapse.stats import erosion_slope  # noqa: E402

VOL = RUNS
SEEDS = {0: VOL / "large/apertus-1.5b", 1: VOL / "p2seed-large-v1/apertus-1.5b"}


def load(base: Path, seed: int):
    gens = sorted(int(p.parent.name[3:]) for p in (base / f"A-s{seed}").glob("gen*/eval.json"))
    rgens = sorted(int(p.parent.name[3:]) for p in (base / f"R-s{seed}").glob("gen*/eval.json"))
    G = max(g for g in gens if g in rgens)
    rd = lambda p: json.loads(p.read_text())
    g0 = rd(base / f"gen0-default-s{seed}" / "eval.json")
    arm = [g0] + [rd(base / f"A-s{seed}" / f"gen{g}" / "eval.json") for g in range(1, G + 1)]
    ctl = [g0] + [rd(base / f"R-s{seed}" / f"gen{g}" / "eval.json") for g in range(1, G + 1)]
    return arm, ctl, G


def main():
    bb_counts = json.loads((AUDIT / "phase1/belebele.json").read_text())["reconstruction"]["languages"]
    nbytes = {l: np.load(HELDOUT / f"{l}.npz")["n_bytes"] for l in LANGS}
    out = {}
    for seed, base in SEEDS.items():
        arm, ctl, G = load(base, seed)
        res = {"generations": G, "languages": {}}
        for l in LANGS:
            tok = erosion_slope(arm, ctl, l, n_boot=1000, seed=7)
            byt = erosion_slope(arm, ctl, l, n_boot=1000, seed=7, denominator=nbytes[l])
            tot = lambda ev: ev[l]["belebele"]["passage_nll"] * bb_counts[l]["total_targets"]
            ys = np.array([tot(arm[g]) - tot(ctl[g]) for g in range(1, G + 1)])
            gs = np.arange(1, G + 1, dtype=float)
            res["languages"][l] = {
                "nats_per_token": tok["slope"], "nats_per_token_ci": tok["ci"],
                "mbits_per_byte": 1000 * byt["slope"] / np.log(2),
                "mbits_per_byte_ci": [1000 * c / np.log(2) for c in byt["ci"]],
                "belebele_total_nats_slope": float(gs @ ys / (gs @ gs)),
            }
        L = res["languages"]
        for l in LANGS:
            L[l]["byte_multiple_of_en"] = L[l]["mbits_per_byte"] / L["en"]["mbits_per_byte"]
            L[l]["token_multiple_of_en"] = L[l]["nats_per_token"] / L["en"]["nats_per_token"]
            L[l]["belebele_multiple_of_en"] = L[l]["belebele_total_nats_slope"] / L["en"]["belebele_total_nats_slope"]
        res["order_bytes"] = sorted(LANGS, key=lambda l: L[l]["mbits_per_byte"])
        res["order_tokens"] = sorted(LANGS, key=lambda l: L[l]["nats_per_token"])
        out[f"s{seed}"] = res
    output("derived/seed1_large.json").write_text(json.dumps(out, indent=1))
    print(f"{'lang':8} " + " ".join(f"{h:>9}" for h in
          ("tok_s0", "tok_s1", "mbB_s0", "mbB_s1", "xB_s0", "xB_s1", "bb_s0", "bb_s1")))
    for l in LANGS:
        a, b = out["s0"]["languages"][l], out["s1"]["languages"][l]
        print(f"{l:8} {a['nats_per_token']:9.4f} {b['nats_per_token']:9.4f} {a['mbits_per_byte']:9.2f} "
              f"{b['mbits_per_byte']:9.2f} {a['byte_multiple_of_en']:9.2f} {b['byte_multiple_of_en']:9.2f} "
              f"{a['belebele_multiple_of_en']:9.2f} {b['belebele_multiple_of_en']:9.2f}")
    print("gens:", out["s0"]["generations"], out["s1"]["generations"])
    print("byte order s0:", out["s0"]["order_bytes"], " s1:", out["s1"]["order_bytes"])
    print("token order s0:", out["s0"]["order_tokens"], " s1:", out["s1"]["order_tokens"])


if __name__ == "__main__":
    main()
