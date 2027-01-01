"""Main CPU re-analysis behind the paper's tables and figures. No GPU, no new runs.

Reads only released result files (see analysis/_paths.py):
  results/runs/**/eval.json, synth_stats.json        (saved per-document losses, sample stats)
  results/heldout/<lang>.npz                         (bytes/chars per held-out document)
  results/audit/phase1/units.json, belebele.json     (Phase 1 audit outputs, used as cross-checks)
  results/derived/numbers.json, extras.json, r120m.json, seed1_large.json
Writes results/numbers/numbers_main.json (every number this analysis adds or recomputes).

Run from the repo root:  python analysis/analysis_main.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from _paths import AUDIT, DERIVED, HELDOUT, REPO, RUNS, output, upstream  # noqa: F401

VOL = RUNS
LANGS = ("en", "hi", "bn", "sw", "hi_latn")
NON_EN = LANGS[1:]
N_BOOT = 1000
SERIES = {
    "0.5B|s0": (VOL / "main-small/apertus-0.5b", 0),
    "0.5B|s1": (VOL / "main-small/apertus-0.5b", 1),
    "1.5B|s0": (VOL / "large/apertus-1.5b", 0),
    "1.5B|s1": (VOL / "p2seed-large-v1/apertus-1.5b", 1),
}
UNITS = ("nats/token", "bits/byte", "bits/character", "relative")


def rd(p):
    return json.loads(Path(p).read_text())


def heldout():
    out = {}
    for l in LANGS:
        z = np.load(HELDOUT / f"{l}.npz")
        out[l] = {k: np.asarray(z[k], float) for k in ("n_bytes", "n_chars", "n_targets")}
    return out


def load_lineage(base: Path, seed: int, arm: str = "A", gen0: str = "default"):
    g0 = rd(base / f"gen0-{gen0}-s{seed}" / "eval.json")
    g0c = rd(base / f"gen0-default-s{seed}" / "eval.json")
    gens = sorted(int(p.parent.name[3:]) for p in (base / f"{arm}-s{seed}").glob("gen*/eval.json"))
    a = [g0] + [rd(base / f"{arm}-s{seed}" / f"gen{g}" / "eval.json") for g in gens]
    r = [g0c] + [rd(base / f"R-s{seed}" / f"gen{g}" / "eval.json") for g in gens]
    return a, r, len(gens)


def slope0(ys):
    gs = np.arange(1, len(ys) + 1, dtype=float)
    return float(gs @ np.asarray(ys) / (gs @ gs))


def erosions(a, r, lang, idx, unit, ho):
    """Per-generation erosion (A minus R) on the documents in idx, in the requested unit."""
    out = []
    for g in range(1, len(a)):
        sa = np.asarray(a[g][lang]["doc_sum"])[idx].sum()
        sr = np.asarray(r[g][lang]["doc_sum"])[idx].sum()
        if unit == "nats/token":
            den = np.asarray(a[g][lang]["doc_n"], float)[idx].sum()
            out.append((sa - sr) / den)
        elif unit == "bits/byte":
            out.append((sa - sr) / ho[lang]["n_bytes"][idx].sum() / np.log(2))
        elif unit == "bits/character":
            out.append((sa - sr) / ho[lang]["n_chars"][idx].sum() / np.log(2))
        elif unit == "relative":
            out.append((sa - sr) / sr)
        else:
            raise ValueError(unit)
    return out


def phase1(ho):
    """Tail slopes in four units for both seeds at both sizes, with document-bootstrap CIs."""
    res = {}
    for key, (base, seed) in SERIES.items():
        a, r, G = load_lineage(base, seed)
        row = {"generations": G}
        for subset in ("tail", "all"):
            for unit in UNITS:
                per = {}
                boots = {}
                for li, l in enumerate(LANGS):
                    tail = np.asarray(a[0][l]["tail"], bool)
                    idx = np.flatnonzero(tail) if subset == "tail" else np.arange(len(tail))
                    es = erosions(a, r, l, idx, unit, ho)
                    rng = np.random.default_rng(20261117 + 97 * li)
                    bs = np.array([slope0(erosions(a, r, l, rng.choice(idx, len(idx)), unit, ho))
                                   for _ in range(N_BOOT)])
                    boots[l] = bs
                    per[l] = {"erosion_by_generation": es, "slope": slope0(es),
                              "slope_ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
                for l in LANGS:
                    for ref in ("en", "hi"):
                        if l == ref:
                            continue
                        ratio = boots[l] / boots[ref]  # independent document draws per language
                        per[l][f"multiple_of_{ref}"] = per[l]["slope"] / per[ref]["slope"]
                        per[l][f"multiple_of_{ref}_ci95"] = [float(x) for x in np.percentile(ratio, [2.5, 97.5])]
                row[f"{subset}|{unit}"] = per
        res[key] = row
    return res


def belebele():
    """Whole-passage total-nat slope vs R as a multiple of English (same formula as the audit)."""
    counts = rd(AUDIT / "phase1/belebele.json")["reconstruction"]["languages"]
    out = {}
    for key, (base, seed) in SERIES.items():
        a, r, G = load_lineage(base, seed)
        sl = {}
        for l in LANGS:
            tot = lambda ev: ev[l]["belebele"]["passage_nll"] * counts[l]["total_targets"]  # noqa: E731
            sl[l] = slope0([tot(a[g]) - tot(r[g]) for g in range(1, G + 1)])
        out[key] = {l: sl[l] / sl["en"] for l in LANGS}
        out[key]["tokens_per_passage"] = {l: counts[l]["total_targets"] / 488 for l in LANGS}
    return out


def rare_survival():
    """Rare-word survival of each teacher's samples relative to a finite real sample targeting the same word count."""
    out = {}
    for key, (base, seed) in SERIES.items():
        dirs = [base / f"gen0-default-s{seed}"] + [base / f"A-s{seed}/gen{g}" for g in range(1, 5)]
        rows = []
        for d in dirs:
            p = d / "synth_stats.json"
            if not p.exists():
                rows.append(None)
                continue
            s = rd(p)
            rows.append({l: s[l]["rare_survival"] / s[l]["rare_survival_control"]
                         if l in s and s[l].get("rare_survival_control") else None for l in LANGS})
        out[key] = rows
    for ph, seed in (("p2gate-native-v1", 0), ("p2seed-native-v1", 1), ("p2seed-native-v1", 2)):
        p = VOL / ph / "apertus-0.5b" / f"gen0-default-s{seed}" / "synth_stats.json"
        if p.exists():
            s = rd(p)
            out[f"0.5B phase2 native|s{seed}"] = [{l: s[l]["rare_survival"] / s[l]["rare_survival_control"]
                                                    for l in LANGS}]
    return out


def ranks(x):
    x = np.asarray(x, float)
    order = x.argsort()
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def exposure(p1, bb, rs):
    ext = rd(DERIVED / "extras.json")["exposure"]["fineweb2_train"]
    words = {l: ext[l]["words"] for l in NON_EN}
    lw = [np.log(words[l]) for l in NON_EN]
    out = {"fineweb2_words": words,
           "hi_over_hi_latn_words": words["hi"] / words["hi_latn"],
           "spearman_log_words": {}}
    for key in SERIES:
        for unit in UNITS:
            v = [p1[key][f"tail|{unit}"][l]["multiple_of_en"] for l in NON_EN]
            out["spearman_log_words"][f"{key}|tail|{unit}"] = spearman(lw, v)
        out["spearman_log_words"][f"{key}|belebele"] = spearman(lw, [bb[key][l] for l in NON_EN])
        g0 = rs[key][0]
        if g0:
            out["spearman_log_words"][f"{key}|rare_survival_gen0"] = spearman(lw, [g0[l] for l in NON_EN])
    return out


def phase1_arms():
    """Arms B (accumulate), D (English-only), S (swap), chained: slopes from the audit's units.json."""
    u = rd(AUDIT / "phase1/units.json")["series"]
    out = {}
    for key, s in u.items():
        t = s["subsets"]["tail"]
        out[key] = {"generations": len(s["generations"]) if isinstance(s["generations"], list) else s["generations"]}
        for unit in ("nats/token", "bits/byte"):
            out[key][unit] = {l: {"slope": t[unit]["languages"][l]["slope"], "ci": t[unit]["languages"][l]["ci"],
                                  "multiple_of_english": (t[unit]["languages"][l].get("multiple_of_english") or {}).get("ratio")}
                              for l in LANGS}
    # reduction of erosion under accumulation, same generations as B has
    red = {}
    for model in ("apertus-0.5b", "apertus-1.5b"):
        b, a = u[f"{model}|B|s0"], u[f"{model}|A|s0"]
        G = len(b["subsets"]["tail"]["bits/byte"]["languages"]["en"]["erosion"]) - 1
        red[model] = {"generations": G}
        for l in LANGS:
            eb = b["subsets"]["tail"]["bits/byte"]["languages"][l]["erosion"][1:G + 1]
            ea = a["subsets"]["tail"]["bits/byte"]["languages"][l]["erosion"][1:G + 1]
            red[model][l] = 1 - slope0(eb) / slope0(ea)
    out["accumulation_reduction_bits_per_byte"] = red
    # arm A multiples of English over the same generations that arm B has (per byte, tail)
    same = {}
    for model in ("apertus-0.5b", "apertus-1.5b"):
        G = red[model]["generations"]
        a = u[f"{model}|A|s0"]["subsets"]["tail"]["bits/byte"]["languages"]
        sl = {l: slope0(a[l]["erosion"][1:G + 1]) for l in LANGS}
        same[model] = {"generations": G, **{l: sl[l] / sl["en"] for l in LANGS}}
    out["arm_A_multiple_of_en_over_B_generations"] = same
    # English-only arm D: spill into each language as a share of that language's own arm-A slope
    spill = {}
    for model, seeds in (("apertus-0.5b", (0, 1)), ("apertus-1.5b", (0,))):
        for sd in seeds:
            d = u[f"{model}|D|s{sd}"]["subsets"]["tail"]
            a = u[f"{model}|A|s{sd}"]["subsets"]["tail"]
            spill[f"{model}|s{sd}"] = {
                l: {"D_slope_mbits_per_byte": 1000 * d["bits/byte"]["languages"][l]["slope"],
                    "D_over_own_A": d["bits/byte"]["languages"][l]["slope"] / a["bits/byte"]["languages"][l]["slope"],
                    "D_over_en_D_tokens": d["nats/token"]["languages"][l]["slope"] / d["nats/token"]["languages"]["en"]["slope"],
                    "D_slope_nats_per_token": d["nats/token"]["languages"][l]["slope"],
                    "D_ci_nats_per_token": d["nats/token"]["languages"][l]["ci"]} for l in LANGS}
    out["english_only_spill"] = spill
    for key in ("apertus-1.5b|A_chained|s0", "apertus-1.5b|B|s0", "apertus-0.5b|B|s0", "apertus-0.5b|S|s0", "apertus-0.5b|S|s1"):
        t = u[key]["subsets"]["tail"]["bits/byte"]["languages"]
        out[key]["byte_multiple_ci"] = {l: t[l]["multiple_of_english"]["ci"] for l in NON_EN}
    return out


def step_and_increment(p1):
    """Split the five-generation trajectory into the generation-1 step and the mean later increment."""
    out = {}
    for key in SERIES:
        for unit in ("bits/byte", "relative"):
            r = p1[key][f"tail|{unit}"]
            row = {}
            for l in LANGS:
                e = r[l]["erosion_by_generation"]
                row[l] = {"step_gen1": e[0], "mean_increment_gen2to5": (e[-1] - e[0]) / (len(e) - 1)}
            for l in LANGS:
                row[l]["step_multiple_of_en"] = row[l]["step_gen1"] / row["en"]["step_gen1"]
                row[l]["increment_multiple_of_en"] = row[l]["mean_increment_gen2to5"] / row["en"]["mean_increment_gen2to5"]
            out[f"{key}|{unit}"] = row
    return out


def phase2():
    n = rd(DERIVED / "numbers.json")
    r = rd(upstream("derived/r120m.json"))
    out = {}
    iv = n["interventions"]
    tab = {}
    for name, d in iv.items():
        e = d["erosion|bits/byte"]
        tab[name] = {l: {"mbits_per_byte": 1000 * e[l][0], "ci95": [1000 * e[l][1], 1000 * e[l][2]],
                         "relative_pct": 100 * d["relative_erosion|bits/byte"][l][0],
                         "change_vs_native_pct": 100 * (e[l][0] / iv["native"]["erosion|bits/byte"][l][0] - 1)}
                     for l in LANGS}
        for l in ("sw", "hi_latn"):
            tab[name][f"{l}_over_en"] = e[l][0] / e["en"][0]
            tab[name][f"{l}_minus_en_mbits"] = 1000 * (e[l][0] - e["en"][0])
    out["interventions"] = tab
    out["seed_band_nats_per_token"] = {l: n["seed_band"]["languages"][l]["nats/token"]["band"] for l in LANGS}
    out["native_three_seeds"] = {
        k: {l: [[round(v, 6) for v in s] for s in n["native_gen1"][k][l]] for l in LANGS} for k in n["native_gen1"]}
    sh = n["share_sweep"]
    out["share_sweep_mbits_per_byte"] = {l: {k: [1000 * x for x in v] for k, v in sh[l].items()} for l in sh}
    lv = n["share_levels_sw"]
    out["share_levels_sw"] = lv
    out["share_gain_2_to_30"] = {"A": lv["A"]["0.02"] - lv["A"]["0.3"], "R": lv["R"]["0.02"] - lv["R"]["0.3"]}
    out["share_gain_2_to_30"]["R_over_A"] = out["share_gain_2_to_30"]["R"] / out["share_gain_2_to_30"]["A"]
    out["share_sw_over_en_at_2pct"] = sh["sw"]["s0|0.02"][0] / sh["en"]["s0|0.02"][0]
    eq = {}
    for l in LANGS:
        b = r[l]
        g = lambda name, f="erosion": b[name]["bits/byte"][f]["estimate"]  # noqa: E731
        ci = lambda name: [1000 * x for x in b[name]["bits/byte"]["erosion"]["ci95"]]  # noqa: E731
        a_gain = g("fixed30m", "level") - g("fresh120_vsR30", "level")
        r_gain = -g("R120_minus_R30")
        eq[l] = {"erosion_30M_matched_recipe_mbits": 1000 * g("fixed30m"), "ci_30M": ci("fixed30m"),
                 "erosion_30M_native_mbits": 1000 * g("native"),
                 "erosion_120M_vs_R30_mbits": 1000 * g("fresh120_vsR30"),
                 "erosion_120M_equal_budget_mbits": 1000 * g("equal_budget_120"), "ci_120M": ci("equal_budget_120"),
                 "synthetic_gain_mbits": 1000 * a_gain, "real_gain_mbits": 1000 * r_gain,
                 "real_over_synthetic_gain": r_gain / a_gain if abs(a_gain) > 1e-9 else None,
                 "synthetic_share_of_real_gain": a_gain / r_gain if abs(r_gain) > 1e-9 else None,
                 "equal_over_30M_matched": g("equal_budget_120") / g("fixed30m"),
                 "equal_over_30M_native": g("equal_budget_120") / g("native"),
                 "relative_pct": {k: 100 * g(k, "relative_erosion") for k in
                                  ("native", "fixed30m", "equal_budget_120")},
                 "recipe_shift_A_at_30M_mbits": 1000 * (g("fixed30m", "level") - g("native", "level")),
                 "control_level_30M_bits_per_byte": g("native", "reference_level")}
    out["equal_budget"] = eq
    return out


def main():
    ho = heldout()
    p1 = phase1(ho)
    bb = belebele()
    rs = rare_survival()
    nums = {"phase1": p1, "belebele_multiple_of_en": bb, "rare_survival_rel": rs,
            "exposure": exposure(p1, bb, rs), "phase1_arms": phase1_arms(), "phase2": phase2(),
            "step_and_increment": step_and_increment(p1)}
    # cross-check against the audit's units.json (seed 0) and derived/seed1_large.json
    u = rd(AUDIT / "phase1/units.json")["series"]
    s1 = rd(upstream("derived/seed1_large.json"))
    chk = []
    for key, ukey in (("0.5B|s0", "apertus-0.5b|A|s0"), ("0.5B|s1", "apertus-0.5b|A|s1"), ("1.5B|s0", "apertus-1.5b|A|s0")):
        for unit, uunit in (("bits/byte", "bits/byte"), ("nats/token", "nats/token"),
                            ("bits/character", "bits/character"), ("relative", "relative_pct")):
            for l in NON_EN:
                mine = p1[key][f"tail|{unit}"][l]["multiple_of_en"]
                ref = u[ukey]["subsets"]["tail"][uunit]["languages"][l]["multiple_of_english"]["ratio"]
                chk.append(abs(mine - ref))
    for l in NON_EN:
        chk.append(abs(p1["1.5B|s1"]["tail|bits/byte"][l]["multiple_of_en"] - s1["s1"]["languages"][l]["byte_multiple_of_en"]))
        chk.append(abs(bb["1.5B|s1"][l] - s1["s1"]["languages"][l]["belebele_multiple_of_en"]))
    nums["cross_check_max_abs_diff_vs_audit"] = float(max(chk))
    output("numbers/numbers_main.json").write_text(json.dumps(nums, indent=1))
    print("max abs diff vs audit files:", max(chk))


if __name__ == "__main__":
    main()
