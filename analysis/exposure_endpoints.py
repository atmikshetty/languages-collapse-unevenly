"""Registered Addendum F endpoints. CPU only.

    python analysis/exposure_endpoints.py            # writes results/derived/exposure_endpoints{,_s01}.json
    python analysis/exposure_endpoints.py RUN_ROOT   # prints JSON for another run tree (tests)

Reads results/runs/acl-exposure-{p,c}-v1 (the two conditions), results/runs/p2gate-native-v1 and
p2seed-native-v1 (historical native cells, descriptive only) and results/heldout/<lang>.npz.

The release copy is F as reported: F's own cells, seed 0 (F's seed-1 rule refused seed 1). Addendum H later
ran seed 1 of both conditions into the same run directories, so the default run reads a copy of the seed-0
cells only; the registered analysis itself (``main``) is unchanged. The default run also writes
results/derived/exposure_endpoints_s01.json: the same analysis on every released seed (0-1), registered by
Addendum H as F's pooled replication.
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

LANGS = C.LANGS
B = 2000
CONDS = {"P": "acl-exposure-p-v1", "C": "acl-exposure-c-v1"}
SEEDS = (0, 1)
HISTORICAL = {0: "p2gate-native-v1", 1: "p2seed-native-v1", 2: "p2seed-native-v1"}


def rd(path):
    return json.loads(Path(path).read_text())


def cell_dirs(run_root, phase, seed):
    base = run_root / phase / "apertus-0.5b"
    lang = C.EXPOSURE_PHASES[phase]
    return {"pre": base / f"pre-{lang}-s{seed}", "g0": base / f"gen0-default-s{seed}",
            "A1": base / f"P2_A-s{seed}/gen1", "R1": base / f"P2_R-s{seed}/gen1"}


def inventory(run_root):
    inv = {}
    for c, phase in CONDS.items():
        for s in SEEDS:
            for k, d in cell_dirs(run_root, phase, s).items():
                inv[f"{c}-s{s}-{k}"] = [f for f in ("eval.json", "done.json") if not (d / f).is_file()]
    return inv


def validate(run_root, seeds):
    """Recipe, initialization and data identity across conditions; raises on any deviation."""
    native = C.PHASES["p2gate-native-v1"]
    counts = {}
    for c, phase in CONDS.items():
        for s in seeds:
            dirs = cell_dirs(run_root, phase, s)
            pre = rd(dirs["pre"] / "done.json")
            if pre["seed"] != s or pre["phase"] != phase or pre["lang"] != C.EXPOSURE_PHASES[phase]:
                raise ValueError(f"{c} s{s}: wrong pre-exposure record")
            counts.setdefault(("pre", s), set()).add((pre["tokens"], pre["train"]["steps"]))
            for k in ("g0", "A1", "R1"):
                t = rd(dirs[k] / "done.json")
                if not (t["phase"] == phase and t["seed"] == s and t["init"].endswith(f"{dirs['pre'].name}/ckpt")
                        and t["train_cfg"] == rd(dirs["pre"] / "done.json")["train_cfg"]
                        and t["tokens_per_gen"] == native.tokens_per_gen):
                    raise ValueError(f"{c} s{s} {k}: recipe or initialization differs")
                if k != "A1":  # A1 trains on each condition's own samples; real mixes must be identical
                    counts.setdefault((k, s), set()).add(json.dumps(t["mix_counts"], sort_keys=True))
    bad = [key for key, v in counts.items() if len(v) != 1]
    if bad:
        raise ValueError(f"P and C differ in token-matched inputs: {bad}")
    return {f"{k}-s{s}": next(iter(v)) if k == "pre" else "identical" for (k, s), v in counts.items()}


def levels(evals, lang, z, ix):
    return ratio(sums(evals, lang, z)[0], z["n_bytes"] * LOG2, ix)


def main(run_root):
    run_root = Path(run_root)
    inv = inventory(run_root)
    complete = [s for s in SEEDS if all(not inv[f"{c}-s{s}-{k}"] for c in CONDS for k in ("A1", "R1"))]
    out = {"addendum": "F", "inventory": inv, "seeds_complete": complete, "bootstrap_draws": B, "rng_seed": 13}
    if not complete:
        out.update(status="incomplete", primary={"status": "incomplete"})
        return out
    out["identity"] = validate(run_root, complete)
    zs = {l: dict(np.load(META / f"{l}.npz")) for l in LANGS}
    ix = {l: draws(zs[l]["tail"], l, n=B) for l in LANGS}
    ev = {(c, s, k): rd(d / "eval.json") for c, phase in CONDS.items() for s in complete
          for k, d in cell_dirs(run_root, phase, s).items()}

    e = {c: {s: {} for s in complete} for c in CONDS}
    for c in CONDS:
        for s in complete:
            for l in LANGS:
                a, r = sums([ev[c, s, "A1"], ev[c, s, "R1"]], l, zs[l])
                e[c][s][l] = ratio(a - r, zs[l]["n_bytes"] * LOG2, ix[l])
    pooled = {c: {l: np.mean([e[c][s][l] for s in complete], axis=0) for l in LANGS} for c in CONDS}
    en_ok = all(np.all(pooled[c]["en"] > 0) for c in CONDS)
    M = {c: {l: pooled[c][l] / pooled[c]["en"] for l in LANGS} for c in CONDS} if en_ok else None
    mb = lambda x: interval(1000 * x)  # noqa: E731  milli-bits per byte

    out["erosion_mbpb"] = {c: {"pooled": {l: mb(pooled[c][l]) for l in LANGS},
                               **{f"s{s}": {l: mb(e[c][s][l]) for l in LANGS} for s in complete}} for c in CONDS}
    seed_mult = {}
    for c in CONDS:
        for s in complete:
            if np.all(e[c][s]["en"] > 0):
                seed_mult[f"{c}-s{s}"] = {l: interval(e[c][s][l] / e[c][s]["en"]) for l in LANGS}
    out["seed_multiples"] = seed_mult

    # Primary
    if not en_ok:
        out["primary"] = {"status": "indeterminate", "reason": "nonpositive pooled English erosion in a draw"}
    else:
        d = M["P"]["hi_latn"] - M["C"]["hi_latn"]
        upper = interval(d)["ci"][1]
        seed_deltas = {}
        for s in complete:
            if all(f"{c}-s{s}" in seed_mult for c in CONDS):
                seed_deltas[f"s{s}"] = (seed_mult[f"P-s{s}"]["hi_latn"]["estimate"]
                                        - seed_mult[f"C-s{s}"]["hi_latn"]["estimate"])
        out["multiples"] = {c: {l: interval(M[c][l]) for l in LANGS} for c in CONDS}
        out["primary"] = {
            "estimand": "M(P,hi-Latn) - M(C,hi-Latn), pooled over complete seeds",
            "difference": interval(d), "relative_change": interval(d / M["C"]["hi_latn"]),
            "status": "supported" if upper < 0 else "unmet",
            "seed_specific_differences": seed_deltas,
            "seed_signs_agree": len({np.sign(v) for v in seed_deltas.values()}) == 1 if seed_deltas else None,
        }
        out["delta_multiples"] = {l: interval(M["P"][l] - M["C"][l]) for l in LANGS}

    # S1 absolute
    d1 = pooled["P"]["hi_latn"] - pooled["C"]["hi_latn"]
    out["S1_absolute"] = {"difference_mbpb": mb(d1), "status": "supported" if interval(d1)["ci"][1] < 0 else "unmet"}

    # S2 generation-0 rare-type coverage relative to an equal real sample
    rho = {}
    for c, phase in CONDS.items():
        for s in complete:
            st = rd(cell_dirs(run_root, phase, s)["g0"] / "synth_stats.json")["hi_latn"]
            rho[f"{c}-s{s}"] = st["rare_survival"] / st["rare_survival_control"]
    diffs = [rho[f"P-s{s}"] - rho[f"C-s{s}"] for s in complete]
    s2 = "supported" if all(x >= 0.02 for x in diffs) else ("unmet" if np.mean(diffs) <= 0 else "indeterminate")
    out["S2_rare_coverage"] = {"rho": rho, "differences": diffs, "mean_difference": float(np.mean(diffs)),
                               "status": s2}

    # S3 specificity: log-ratio contrasts (English cancels)
    s3 = {}
    needed = [pooled[c][l] for c in CONDS for l in ("hi_latn", "sw", "hi")]
    if all(np.all(x > 0) for x in needed):
        lr = lambda l: np.log(pooled["P"][l] / pooled["C"][l])  # noqa: E731
        for v in ("sw", "hi"):
            s3[v] = interval(lr("hi_latn") - lr(v))
        s3["status"] = "supported" if all(s3[v]["ci"][1] < 0 for v in ("sw", "hi")) else "unmet"
        s3["log_ratio_P_over_C"] = {l: interval(lr(l)) for l in ("hi_latn", "sw", "hi")}
    else:
        s3["status"] = "indeterminate"
    out["S3_specificity"] = s3

    # Manipulation check: pre-exposed checkpoints' held-out tail bits/byte, P - C (pooled over seeds)
    man = {}
    for l in LANGS:
        lev = {c: np.mean([levels([ev[c, s, "pre"]], l, zs[l], ix[l]) for s in complete], axis=0) for c in CONDS}
        man[l] = {"P_bpb": interval(lev["P"]), "C_bpb": interval(lev["C"]), "P_minus_C_mbpb": mb(lev["P"] - lev["C"])}
    out["manipulation_check_pre_tail"] = man
    out["levels_bpb"] = {k: {c: {l: interval(np.mean([levels([ev[c, s, k]], l, zs[l], ix[l]) for s in complete], 0))
                                 for l in LANGS} for c in CONDS} for k in ("g0", "R1", "A1")}

    # Descriptive: historical H100 native seeds 0-2 (no extra pre-exposure), same draws
    hist = {}
    for s, phase in HISTORICAL.items():
        base = RUNS / phase / "apertus-0.5b"  # archived H100 cells
        a, r = base / f"P2_A-s{s}/gen1/eval.json", base / f"P2_R-s{s}/gen1/eval.json"
        if a.is_file() and r.is_file():
            ea, er = rd(a), rd(r)
            hist[s] = {l: ratio(np.subtract(*sums([ea, er], l, zs[l])), zs[l]["n_bytes"] * LOG2, ix[l]) for l in LANGS}
    if hist:
        hp = {l: np.mean([h[l] for h in hist.values()], axis=0) for l in LANGS}
        out["historical_native_h100"] = {
            "seeds": sorted(hist), "erosion_mbpb": {l: mb(hp[l]) for l in LANGS},
            "multiples": {l: interval(hp[l] / hp["en"]) for l in LANGS} if np.all(hp["en"] > 0) else None,
            "note": "descriptive only: different hardware (H100) and no pre-exposure stage"}
    out["status"] = "complete" if len(complete) == len(SEEDS) else "complete-for-" + ",".join(map(str, complete))
    return out


def f_cells(run_root, dst):
    """Copy F's own cells (seed 0) of both conditions from ``run_root`` into ``dst``; returns ``dst``."""
    for phase in CONDS.values():
        shutil.copytree(Path(run_root) / phase, Path(dst) / phase,
                        ignore=lambda _, names: [n for n in names if n.endswith("-s1")])
    return Path(dst)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(main(sys.argv[1]), indent=2))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            reported = main(f_cells(RUNS, tmp))
        output("derived/exposure_endpoints.json").write_text(json.dumps(reported, indent=2) + "\n")
        output("derived/exposure_endpoints_s01.json").write_text(json.dumps(main(RUNS), indent=2) + "\n")
