"""Registered Addendum H endpoints. CPU only.

    python analysis/exposure_h_endpoints.py            # writes results/derived/exposure_h_endpoints.json
    python analysis/exposure_h_endpoints.py RUN_ROOT   # prints JSON for another run tree (tests)

Reads results/runs/acl-exposure-{phi,p,c,psw}-v1 and results/heldout/<lang>.npz. Seed 0 of P_hiL and C are F's
collected cells; everything else is H's. The pooled replication of F is computed by F's own registered script
(analysis/exposure_endpoints.py) and embedded under "F_registered_script".

The release copy is H as reported: H's cells and F's, with P_sw at seed 0 only (H's exploratory arm). Addendum K
later ran P_sw seed 1 into the same run directory, so the default run reads a copy without that seed; the
registered analysis itself (``main``) is unchanged, and K's analysis is analysis/seeds_k_endpoints.py.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import RUNS, output  # noqa: E402
from analysis_v2 import LOG2, META, draws, interval, ratio, sums  # noqa: E402
from collapse import config as C  # noqa: E402
from collapse.exposure_h import N_F  # noqa: E402

LANGS = C.LANGS
B = 2000
CONDS = {"P_hi": "acl-exposure-phi-v1", "P_hiL": "acl-exposure-p-v1", "C": "acl-exposure-c-v1",
         "P_sw": "acl-exposure-psw-v1"}
OWN = {"P_hi": "hi", "P_hiL": "hi_latn", "P_sw": "sw"}
SEEDS = (0, 1)


def rd(path):
    return json.loads(Path(path).read_text())


def cell_dirs(run_root, phase, seed):
    base = run_root / phase / "apertus-0.5b"
    lang = C.EXPOSURE_ALL_PHASES[phase]
    return {"pre": base / f"pre-{lang}-s{seed}", "g0": base / f"gen0-default-s{seed}",
            "A1": base / f"P2_A-s{seed}/gen1", "R1": base / f"P2_R-s{seed}/gen1"}


def inventory(run_root):
    return {f"{c}-s{s}-{k}": [f for f in ("eval.json", "done.json") if not (d / f).is_file()]
            for c, phase in CONDS.items() for s in SEEDS for k, d in cell_dirs(run_root, phase, s).items()}


def is_complete(inv, c, s):
    return all(not inv[f"{c}-s{s}-{k}"] for k in ("pre", "g0", "A1", "R1"))


def validate(run_root, cells):
    """Recipe, initialization and data identity across all present condition-seeds; raises on any deviation."""
    native = C.PHASES["p2gate-native-v1"]
    counts, pre_meta = {}, {}
    for c, s in cells:
        phase = CONDS[c]
        dirs = cell_dirs(run_root, phase, s)
        pre = rd(dirs["pre"] / "done.json")
        if (pre["seed"], pre["phase"], pre["lang"]) != (s, phase, C.EXPOSURE_ALL_PHASES[phase]):
            raise ValueError(f"{c} s{s}: wrong pre-exposure record")
        if pre["tokens"] != N_F or pre["order_seed"] != 100 * s + 50:
            raise ValueError(f"{c} s{s}: pre-exposure tokens or order seed differ from the registration")
        pre_meta[f"{c}-s{s}"] = {"steps": pre["train"]["steps"], "rows": pre["train"]["rows"],
                                 "train_s": round(pre["train_s"])}
        counts.setdefault("pre_steps", set()).add((pre["tokens"], pre["train"]["steps"], pre["train"]["rows"]))
        counts.setdefault("pre_cfg", set()).add(json.dumps(pre["train_cfg"], sort_keys=True))
        for k in ("g0", "A1", "R1"):
            t = rd(dirs[k] / "done.json")
            if not (t["phase"] == phase and t["seed"] == s and t["init"].endswith(f"{dirs['pre'].name}/ckpt")
                    and t["train_cfg"] == pre["train_cfg"] and t["tokens_per_gen"] == native.tokens_per_gen):
                raise ValueError(f"{c} s{s} {k}: recipe or initialization differs")
            if k != "A1":  # real mixes must be identical across conditions within a seed
                counts.setdefault((k, s), set()).add(json.dumps(t["mix_counts"], sort_keys=True))
    bad = [str(key) for key, v in counts.items() if len(v) != 1]
    if bad:
        raise ValueError(f"conditions differ in token-matched inputs: {bad}")
    return {"pre_tokens_steps_rows": list(next(iter(counts["pre_steps"]))), "pre": pre_meta,
            "real_mixes": "identical across conditions within each seed"}


def main(run_root):
    run_root = Path(run_root)
    inv = inventory(run_root)
    done = {(c, s) for c in CONDS for s in SEEDS if is_complete(inv, c, s)}
    out = {"addendum": "H", "complete_cells": sorted(f"{c}-s{s}" for c, s in done),
           "missing": {k: v for k, v in inv.items() if v}, "bootstrap_draws": B, "rng_seed": 13}
    if not done:
        out["primary"] = {"status": "incomplete"}
        return out
    out["identity"] = validate(run_root, sorted(done))
    zs = {l: dict(np.load(META / f"{l}.npz")) for l in LANGS}
    ix = {l: draws(zs[l]["tail"], l, n=B) for l in LANGS}
    ev = {(c, s, k): rd(d / "eval.json") for c, s in done for k, d in cell_dirs(run_root, CONDS[c], s).items()}
    e = {}
    for c, s in done:
        for l in LANGS:
            a, r = sums([ev[c, s, "A1"], ev[c, s, "R1"]], l, zs[l])
            e[c, s, l] = ratio(a - r, zs[l]["n_bytes"] * LOG2, ix[l])
    mb = lambda x: interval(1000 * x)  # noqa: E731  milli-bits per byte
    pos = lambda *xs: all(np.all(x > 0) for x in xs)  # noqa: E731

    out["erosion_mbpb"] = {f"{c}-s{s}": {l: mb(e[c, s, l]) for l in LANGS} for c, s in sorted(done)}
    out["multiples"] = {f"{c}-s{s}": ({l: interval(e[c, s, l] / e[c, s, "en"]) for l in LANGS}
                                      if pos(e[c, s, "en"]) else "indeterminate: English erosion <= 0 in a draw")
                        for c, s in sorted(done)}

    def ebar(c, l, seeds):
        return np.mean([e[c, s, l] for s in seeds], axis=0)

    def d_stat(seeds):
        """D = ln[e(P_hi,hi)/e(C,hi)] - ln[e(P_hiL,hiL)/e(C,hiL)] on ebar over ``seeds``."""
        parts = [ebar("P_hi", "hi", seeds), ebar("C", "hi", seeds), ebar("P_hiL", "hi_latn", seeds),
                 ebar("C", "hi_latn", seeds)]
        if not pos(*parts):
            return {"status": "indeterminate", "reason": "an erosion is <= 0 in a draw",
                    "abs_hi_mbpb": mb(parts[0] - parts[1]), "abs_hi_latn_mbpb": mb(parts[2] - parts[3])}
        d = np.log(parts[0] / parts[1]) - np.log(parts[2] / parts[3])
        iv = interval(d)
        return {"D": iv, "R_P_hi_hi": interval(np.log(parts[0] / parts[1])),
                "R_P_hiL_hi_latn": interval(np.log(parts[2] / parts[3])),
                "pct_change_hi": interval(100 * (parts[0] / parts[1] - 1)),
                "pct_change_hi_latn": interval(100 * (parts[2] / parts[3] - 1)),
                "status": "supported" if iv["ci"][0] > 0 else "unmet", "seeds": list(seeds)}

    trio = lambda s: all((c, s) in done for c in ("P_hi", "P_hiL", "C"))  # noqa: E731

    # Primary: seed 0
    if not trio(0):
        out["primary"] = {"status": "incomplete", "reason": "P_hi, P_hiL or C seed 0 lacks A1 or R1"}
    else:
        out["primary"] = {"estimand": "D = ln[e(P_hi,hi)/e(C,hi)] - ln[e(P_hiL,hi-Latn)/e(C,hi-Latn)], seed 0",
                          "rule": "supported if lower 95% endpoint > 0", **d_stat((0,))}
        dh = e["P_hi", 0, "hi"] - e["C", 0, "hi"]
        lo, hi_ = interval(dh)["ci"]
        out["H_S1_abs_hi"] = {"difference_mbpb": mb(dh), "P_hi_mbpb": mb(e["P_hi", 0, "hi"]),
                              "C_mbpb": mb(e["C", 0, "hi"]),
                              "label": "reduction" if hi_ < 0 else ("increase" if lo > 0 else "no detectable change")}
        if pos(e["P_hi", 0, "en"], e["C", 0, "en"]):
            mp, mc = e["P_hi", 0, "hi"] / e["P_hi", 0, "en"], e["C", 0, "hi"] / e["C", 0, "en"]
            out["H_S1_abs_hi"]["multiples"] = {"P_hi": interval(mp), "C": interval(mc), "difference": interval(mp - mc)}

    # H-S2: seed 1 alone and pooled seeds
    s2 = {}
    if trio(1):
        s2["seed1"] = d_stat((1,))
    pooled = [s for s in SEEDS if trio(s)]
    if len(pooled) > 1:
        s2["pooled"] = d_stat(tuple(pooled))
    out["H_S2_D_seed1_pooled"] = s2 or {"status": "incomplete"}

    # H-R: replication of F at seed 1 alone (F's rules)
    if all((c, 1) in done for c in ("P_hiL", "C")):
        r = {}
        if pos(e["P_hiL", 1, "en"], e["C", 1, "en"]):
            mp = e["P_hiL", 1, "hi_latn"] / e["P_hiL", 1, "en"]
            mc = e["C", 1, "hi_latn"] / e["C", 1, "en"]
            iv = interval(mp - mc)
            r["primary_seed1"] = {"delta_M": iv, "M_P": interval(mp), "M_C": interval(mc),
                                  "relative_change": interval((mp - mc) / mc),
                                  "status": "replicated" if iv["ci"][1] < 0 else "not replicated"}
        else:
            r["primary_seed1"] = {"status": "indeterminate"}
        d1 = e["P_hiL", 1, "hi_latn"] - e["C", 1, "hi_latn"]
        r["S1_seed1"] = {"difference_mbpb": mb(d1), "status": "supported" if interval(d1)["ci"][1] < 0 else "unmet"}
        need = [e[c, 1, l] for c in ("P_hiL", "C") for l in ("hi_latn", "sw", "hi")]
        if pos(*need):
            lr = lambda l: np.log(e["P_hiL", 1, l] / e["C", 1, l])  # noqa: E731
            s3 = {v: interval(lr("hi_latn") - lr(v)) for v in ("sw", "hi")}
            s3["status"] = "supported" if all(s3[v]["ci"][1] < 0 for v in ("sw", "hi")) else "unmet"
            s3["log_ratio_P_over_C"] = {l: interval(lr(l)) for l in ("hi_latn", "sw", "hi")}
            r["S3_seed1"] = s3
        else:
            r["S3_seed1"] = {"status": "indeterminate"}
        out["H_R_replication_seed1"] = r
    else:
        out["H_R_replication_seed1"] = {"status": "incomplete"}

    # Run-to-run: C seed 0 (F) vs C seed 1 (H)
    if all(("C", s) in done for s in SEEDS):
        out["C_seed0_vs_seed1"] = {l: {"s1_minus_s0_mbpb": mb(e["C", 1, l] - e["C", 0, l])} for l in LANGS}

    # Manipulation check: pre-exposed checkpoints' held-out tail bits/byte, P_x - C, per seed
    lev = {(c, s): {l: ratio(sums([ev[c, s, "pre"]], l, zs[l])[0], zs[l]["n_bytes"] * LOG2, ix[l]) for l in LANGS}
           for c, s in done}
    man = {}
    for c in ("P_hi", "P_hiL", "P_sw"):
        for s in SEEDS:
            if (c, s) in done and ("C", s) in done:
                man[f"{c}-s{s}"] = {l: mb(lev[c, s][l] - lev["C", s][l]) for l in LANGS}
    out["manipulation_check_pre_tail_P_minus_C_mbpb"] = man
    out["pre_tail_bpb"] = {f"{c}-s{s}": {l: interval(lev[c, s][l]) for l in LANGS} for c, s in sorted(done)}
    gl = {}
    for k in ("g0", "R1"):
        for c, s in sorted(done):
            gl.setdefault(k, {})[f"{c}-s{s}"] = {
                l: interval(ratio(sums([ev[c, s, k]], l, zs[l])[0], zs[l]["n_bytes"] * LOG2, ix[l])) for l in LANGS}
    out["levels_bpb"] = gl
    rho = {}
    for c, s in sorted(done):
        st = rd(cell_dirs(run_root, CONDS[c], s)["g0"] / "synth_stats.json")
        rho[f"{c}-s{s}"] = {l: st[l]["rare_survival"] / st[l]["rare_survival_control"] for l in LANGS if l in st}
    out["g0_rare_coverage_rho"] = rho

    # Exploratory: Swahili
    if ("P_sw", 0) in done and trio(0):
        parts = [e["P_sw", 0, "sw"], e["C", 0, "sw"], e["P_hiL", 0, "hi_latn"], e["C", 0, "hi_latn"],
                 e["P_hi", 0, "hi"], e["C", 0, "hi"]]
        if pos(*parts):
            r_sw, r_hil, r_hi = (np.log(parts[0] / parts[1]), np.log(parts[2] / parts[3]),
                                 np.log(parts[4] / parts[5]))
            closer = np.abs(r_sw - r_hil) < np.abs(r_sw - r_hi)
            out["exploratory_P_sw"] = {
                "R_P_sw_sw": interval(r_sw), "pct_change_sw": interval(100 * (np.exp(r_sw) - 1)),
                "abs_sw_mbpb": mb(parts[0] - parts[1]),
                "closer_to_hi_latn_than_hi": {"full_sample": bool(closer[0]),
                                              "share_of_draws": float(closer[1:].mean())},
                "R_P_sw_minus_R_P_hiL": interval(r_sw - r_hil), "R_P_sw_minus_R_P_hi": interval(r_sw - r_hi),
                "label": "exploratory"}
        else:
            out["exploratory_P_sw"] = {"status": "indeterminate"}
    else:
        out["exploratory_P_sw"] = {"status": "not run" if not any(c == "P_sw" for c, _ in done) else "incomplete"}

    import exposure_endpoints as F  # F's registered script, unchanged: pooled replication over seeds 0-1

    out["F_registered_script"] = F.main(run_root)
    return out


def h_cells(run_root, dst):
    """Copy the four conditions' cells as H reported them (P_sw seed 0 only) into ``dst``; returns ``dst``."""
    for c, phase in CONDS.items():
        k_seed = (lambda _, names: [n for n in names if n.endswith("-s1")]) if c == "P_sw" else None
        shutil.copytree(Path(run_root) / phase, Path(dst) / phase, ignore=k_seed)
    return Path(dst)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(main(sys.argv[1]), indent=2))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            reported = main(h_cells(RUNS, tmp))
        output("derived/exposure_h_endpoints.json").write_text(json.dumps(reported, indent=2) + "\n")
