"""Registered Addendum K endpoints. CPU only.

    python analysis/seeds_k_endpoints.py                       # writes results/derived/seeds_k_endpoints.json
    python analysis/seeds_k_endpoints.py --run-root RUN_ROOT   # prints JSON for another run tree (tests)

K1 uses J's own estimator functions (analysis/qwen3b_endpoints.py: inventory, erosion_samples, summarize; 1,000
draws) on results/runs/acl-qwen3b-v1, seeds 0 (J) and 1 (K). K2 uses H's estimator (analysis/exposure_h_endpoints.py:
cell layout, identity validation; 2,000 draws) on results/runs/acl-exposure-{phi,p,c,psw}-v1, with the registered
D_sw = ln[e(P_hi,hi)/e(C,hi)] - ln[e(P_sw,sw)/e(C,sw)]. The published cross-checks read J's and H's endpoint files
(results/derived/qwen3b_endpoints.json, exposure_h_endpoints.json).

Qwen2.5-3B is under the Qwen Research License (non-commercial research and evaluation only); K1's outputs are
per-document losses and summaries, no weights, samples or other derivatives of the model.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import RUNS, output, upstream  # noqa: E402
import exposure_h_endpoints as HE  # noqa: E402
import qwen3b_endpoints as JE  # noqa: E402
from analysis_v2 import LOG2, META, draws, interval, ratio, sums  # noqa: E402
from collapse import config as C  # noqa: E402

LANGS = C.LANGS


def rule_r(summary):
    """J's rule on a summarize() output, with its label."""
    return {k: summary.get(k) for k in ("status", "checks", "ordering", "tail_counts")}


def k1(run_root):
    p = C.PHASES[C.QWEN3B_PHASE]
    base = run_root / p.run_name / p.model
    inv, evals, complete = JE.inventory(base, (0, 1))
    out = {"phase": C.QWEN3B_PHASE, "inventory": inv, "complete_seeds": complete}
    if 1 not in complete:
        out.update(K1_P={"status": "incomplete", "note": "seed 1 incomplete; J's single-seed result stands"},
                   K1_R={"status": "incomplete"})
        return out
    if 0 not in complete:
        raise ValueError("J's seed 0 must be present locally")
    s1, c1 = JE.erosion_samples(evals, [1])
    s01, c01 = JE.erosion_samples(evals, [0, 1])
    m1 = {m: JE.summarize(s1[m], c1[m]) for m in JE.MODES}
    m01 = {m: JE.summarize(s01[m], c01[m]) for m in JE.MODES}
    rows = m01["native"]["rows"]
    out["K1_P"] = {"label": "2 seeds (0, 1); seed 0 seen before registration",
                   "rule": "pooled M > 1.5 and CI low > 1 for sw and hi_latn (J's primary)",
                   **rule_r(m01["native"]),
                   "english_draws_nonpositive_by_seed": {k: rows[k]["english_draws_nonpositive"] for k in rows}}
    out["K1_R"] = {"label": "single-seed (seed 1 alone)", "rule": "J's primary rule on seed 1 alone",
                   **rule_r(m1["native"])}
    out["secondary_pooled"] = {"S1_ordering": m01["native"]["ordering"],
                               "S2_jointly_complete": m01["jointly_complete"],
                               "shared_window": m01["shared_window"]}
    out["secondary_seed1"] = {"S1_ordering": m1["native"]["ordering"],
                              "S2_jointly_complete": m1["jointly_complete"], "shared_window": m1["shared_window"]}
    out["native_pooled"] = m01["native"]
    out["native_seed1"] = m1["native"]
    # Seed 0 recomputed here must equal J's published single-seed row (same estimator, same draws).
    pub = json.loads(upstream("derived/qwen3b_endpoints.json").read_text())
    out["seed0_matches_published_J"] = pub["native"]["rows"]["s0"] == rows["s0"]
    out["descriptive"] = JE.descriptives(base, evals, [0, 1])
    out["size_trend"] = JE.size_trend(m01["native"])
    return out


mb = lambda x: interval(1000 * x)  # noqa: E731  milli-bits per byte
pos = lambda *xs: all(np.all(x > 0) for x in xs)  # noqa: E731


def erosions(run_root, cells):
    """H's per-byte tail erosion rows (2,000 draws, RNG 13) for every (condition, seed) in ``cells``."""
    zs = {l: dict(np.load(META / f"{l}.npz")) for l in LANGS}
    ix = {l: draws(zs[l]["tail"], l, n=HE.B) for l in LANGS}
    ev = {(c, s, k): HE.rd(d / "eval.json") for c, s in cells
          for k, d in HE.cell_dirs(run_root, HE.CONDS[c], s).items()}
    e = {}
    for c, s in cells:
        for l in LANGS:
            a, r = sums([ev[c, s, "A1"], ev[c, s, "R1"]], l, zs[l])
            e[c, s, l] = ratio(a - r, zs[l]["n_bytes"] * LOG2, ix[l])
    return e, ev, zs, ix


def ebar(e, c, l, seeds):
    return np.mean([e[c, s, l] for s in seeds], axis=0)


def d_sw(e, seeds):
    """Registered: D_sw = ln[e(P_hi,hi)/e(C,hi)] - ln[e(P_sw,sw)/e(C,sw)] on ebar over ``seeds``."""
    parts = [ebar(e, "P_hi", "hi", seeds), ebar(e, "C", "hi", seeds), ebar(e, "P_sw", "sw", seeds),
             ebar(e, "C", "sw", seeds)]
    if not pos(*parts):
        return {"status": "indeterminate", "reason": "an erosion is <= 0 in a draw", "seeds": list(seeds),
                "abs_hi_mbpb": mb(parts[0] - parts[1]), "abs_sw_mbpb": mb(parts[2] - parts[3])}
    r_hi, r_sw = np.log(parts[0] / parts[1]), np.log(parts[2] / parts[3])
    d = r_hi - r_sw
    iv = interval(d)
    return {"D_sw": iv, "R_P_hi_hi": interval(r_hi), "R_P_sw_sw": interval(r_sw),
            "pct_change_hi": interval(100 * (np.exp(r_hi) - 1)), "pct_change_sw": interval(100 * (np.exp(r_sw) - 1)),
            "share_draws_positive": float((d[1:] > 0).mean()),
            "status": "supported" if iv["ci"][0] > 0 else "unmet", "seeds": list(seeds)}


def sw_change(e, seeds):
    """K2-S2 (absolute change, H-S1's label) and K2-S3 (change in multiple of English)."""
    psw, c = ebar(e, "P_sw", "sw", seeds), ebar(e, "C", "sw", seeds)
    diff = psw - c
    lo, hi_ = interval(diff)["ci"]
    res = {"P_sw_mbpb": mb(psw), "C_mbpb": mb(c), "difference_mbpb": mb(diff),
           "label": "reduction" if hi_ < 0 else ("increase" if lo > 0 else "no detectable change"),
           "pct_change": interval(100 * (psw / c - 1)) if pos(c) else None, "seeds": list(seeds)}
    en_p, en_c = ebar(e, "P_sw", "en", seeds), ebar(e, "C", "en", seeds)
    if pos(en_p, en_c):
        mp, mc = psw / en_p, c / en_c
        res["multiple"] = {"P_sw": interval(mp), "C": interval(mc), "difference": interval(mp - mc),
                           "status": "computed"}
    else:
        res["multiple"] = {"status": "indeterminate: English erosion <= 0 in a draw"}
    return res


def closer(e, done, seeds):
    """H's exploratory comparison (descriptive in K): is R(P_sw,sw) closer to R(P_hiL,hi-Latn) than to R(P_hi,hi)?"""
    if not all((c, s) in done for c in ("P_hiL", "P_hi", "C", "P_sw") for s in seeds):
        return {"status": "incomplete"}
    parts = [ebar(e, "P_sw", "sw", seeds), ebar(e, "C", "sw", seeds), ebar(e, "P_hiL", "hi_latn", seeds),
             ebar(e, "C", "hi_latn", seeds), ebar(e, "P_hi", "hi", seeds), ebar(e, "C", "hi", seeds)]
    if not pos(*parts):
        return {"status": "indeterminate"}
    r_sw, r_hil, r_hi = (np.log(parts[0] / parts[1]), np.log(parts[2] / parts[3]), np.log(parts[4] / parts[5]))
    cl = np.abs(r_sw - r_hil) < np.abs(r_sw - r_hi)
    return {"R_P_hiL_hi_latn": interval(r_hil), "R_P_sw_minus_R_P_hiL": interval(r_sw - r_hil),
            "R_P_sw_minus_R_P_hi": interval(r_sw - r_hi),
            "closer_to_hi_latn_than_hi": {"full_sample": bool(cl[0]), "share_of_draws": float(cl[1:].mean())},
            "seeds": list(seeds), "label": "descriptive"}


def k2(run_root):
    run_root = Path(run_root)
    inv = HE.inventory(run_root)
    done = {(c, s) for c in HE.CONDS for s in HE.SEEDS if HE.is_complete(inv, c, s)}
    out = {"complete_cells": sorted(f"{c}-s{s}" for c, s in done), "bootstrap_draws": HE.B, "rng_seed": 13}
    need1 = {("P_hi", 1), ("C", 1), ("P_sw", 1)}
    if not need1 <= done:
        out["primary"] = {"status": "incomplete", "missing": sorted(f"{c}-s{s}" for c, s in need1 - done)}
        return out
    try:
        out["identity"] = HE.validate(run_root, sorted(done))
    except ValueError as exc:
        out["primary"] = {"status": "incomplete", "reason": f"identity check failed: {exc}"}
        return out
    e, ev, zs, ix = erosions(run_root, sorted(done))
    pooled = (0, 1) if {("P_sw", 0), ("P_hi", 0), ("C", 0)} <= done else None
    out["primary"] = {"estimand": "D_sw = ln[e(P_hi,hi)/e(C,hi)] - ln[e(P_sw,sw)/e(C,sw)], seed 1",
                      "rule": "supported if the lower 95% endpoint > 0; H's indeterminate rule", **d_sw(e, (1,))}
    out["K2_S1_pooled_D_sw"] = ({"note": "seed 0 was seen before registration", **d_sw(e, pooled)} if pooled
                                else {"status": "incomplete"})
    out["seed0_D_sw_seen"] = d_sw(e, (0,)) if pooled else None
    out["K2_S2_S3_sw_change"] = {"seed1": sw_change(e, (1,)), "pooled": sw_change(e, pooled) if pooled else None,
                                 "seed0_seen": sw_change(e, (0,)) if pooled else None}
    out["closer_to_hi_latn_than_hi"] = {"seed1": closer(e, done, (1,)),
                                        "pooled": closer(e, done, pooled) if pooled else None}
    lev = {(c, s): {l: ratio(sums([ev[c, s, "pre"]], l, zs[l])[0], zs[l]["n_bytes"] * LOG2, ix[l]) for l in LANGS}
           for c, s in done}
    out["manipulation_check_pre_tail_P_sw_minus_C_mbpb"] = {
        f"s{s}": {l: mb(lev["P_sw", s][l] - lev["C", s][l]) for l in LANGS} for s in (0, 1) if ("P_sw", s) in done}
    out["erosion_mbpb"] = {f"{c}-s{s}": {l: mb(e[c, s, l]) for l in LANGS} for c, s in sorted(done)}
    out["multiples"] = {f"{c}-s{s}": ({l: interval(e[c, s, l] / e[c, s, "en"]) for l in LANGS}
                                      if pos(e[c, s, "en"]) else "indeterminate") for c, s in sorted(done)}
    if pooled:  # Table 4 (tab:exposure) P_sw row: pooled seed means, as the other rows
        out["P_sw_pooled"] = {"erosion_mbpb": {l: mb(ebar(e, "P_sw", l, pooled)) for l in LANGS},
                              "multiple": ({l: interval(ebar(e, "P_sw", l, pooled) / ebar(e, "P_sw", "en", pooled))
                                            for l in LANGS} if pos(ebar(e, "P_sw", "en", pooled)) else "indeterminate"),
                              "seeds": list(pooled)}
    if ("P_sw", 0) in done:
        out["P_sw_s1_minus_s0_mbpb"] = {l: mb(e["P_sw", 1, l] - e["P_sw", 0, l]) for l in LANGS}
    out["P_sw_s1_levels_bpb"] = {
        k: {l: interval(ratio(sums([ev["P_sw", 1, k]], l, zs[l])[0], zs[l]["n_bytes"] * LOG2, ix[l]))
            for l in LANGS} for k in ("g0", "R1")}
    st = HE.rd(HE.cell_dirs(run_root, HE.CONDS["P_sw"], 1)["g0"] / "synth_stats.json")
    out["P_sw_s1_g0_rare_coverage_rho"] = {l: st[l]["rare_survival"] / st[l]["rare_survival_control"]
                                           for l in LANGS if l in st}
    pub = json.loads(upstream("derived/exposure_h_endpoints.json").read_text())
    if pooled:  # H's published seed-0 / comparator numbers must be reproduced by this estimator
        out["matches_published_H"] = {
            "D_sw_seed0": (pub["exploratory_P_sw"]["R_P_sw_minus_R_P_hi"]["estimate"]
                           == -out["seed0_D_sw_seen"]["D_sw"]["estimate"]),
            **{f"erosion_{k}": pub["erosion_mbpb"][k] == out["erosion_mbpb"][k] for k in ("P_sw-s0", "C-s1", "P_hi-s1")}}
    return out


def main(run_root):
    return {"addendum": "K", "K1": k1(run_root), "K2": k2(run_root)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, help="print JSON for this run tree instead of writing the release copy")
    args = ap.parse_args()
    if args.run_root is not None:
        print(json.dumps(main(args.run_root), indent=2, allow_nan=False))
    else:
        output("derived/seeds_k_endpoints.json").write_text(json.dumps(main(RUNS), indent=2, allow_nan=False) + "\n")
