"""Addendum I registered endpoints. CPU only.

    python analysis/qwen05_long_endpoints.py                       # writes results/derived/qwen05_long_endpoints.json
    python analysis/qwen05_long_endpoints.py --run-root RUN_ROOT   # prints JSON for another run tree (tests)

Reads results/runs/acl-qwen05-v1 (G's generations 0-1), results/runs/acl-qwen05long-v1 (generations 2-5),
results/runs/main-small (the archived Apertus-0.5B five-generation cells, descriptive comparison),
results/heldout/<lang>.npz and I's collect receipt in results/audit/acl/qwen05long (held-out character counts).

Five-generation through-origin per-byte tail-erosion slopes (Table 2's estimator, analysis_v2.slope), pooled over
complete seeds, as multiples of English, with 1,000 paired document bootstraps (analysis_v2.draws, seed 13).
Generation 1 is Addendum G's A1/R1; generations 2-5 are Addendum I's.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import AUDIT, RUNS, output  # noqa: E402
from analysis_v2 import LANGS, LOG2, META, SERIES, draws, interval, load_lineage, ratio, rd, slope, sums  # noqa: E402
from collapse import config as C  # noqa: E402

PRIMARY = ("sw", "hi_latn")
LOWER = ("hi", "bn")
GENS = (1, 2, 3, 4, 5)
MODES = ("native", "jointly_complete", "shared_window")
UNITS = ("bits/byte", "nats/token", "bits/char", "relative")
SCALE = {"bits/byte": 1000, "nats/token": 1000, "bits/char": 1000, "relative": 100}  # milli-units; percent


def cell_paths(run_root, seed):
    g = C.PHASES[C.QWEN05_PHASE]
    i = C.PHASES[C.QWEN05LONG_PHASE]
    gb, ib = run_root / g.run_name / g.model, run_root / i.run_name / i.model
    cells = {("g0", 0): gb / f"gen0-default-s{seed}", ("A", 1): gb / f"A-s{seed}/gen1", ("R", 1): gb / f"R-s{seed}/gen1"}
    for gen in GENS[1:]:
        for arm in ("A", "R"):
            cells[arm, gen] = ib / f"{arm}-s{seed}/gen{gen}"
    return cells


def inventory(run_root):
    inv, evals, complete = {}, {}, []
    for seed in C.PHASES[C.QWEN05LONG_PHASE].seeds:
        ok = True
        for key, d in cell_paths(run_root, seed).items():
            missing = [f for f in ("eval.json", "done.json") if not (d / f).is_file()]
            inv[f"s{seed}-{key[0]}{key[1]}"] = {"path": str(d.relative_to(run_root)), "missing": missing}
            if missing:
                ok = False
            else:
                evals[seed, key] = rd(d / "eval.json")
        # I's installed copy of G's A1 evaluation must equal G's.
        copy = run_root / f"{C.PHASES[C.QWEN05LONG_PHASE].run_name}/qwen2.5-0.5b/A-s{seed}/gen1/eval.json"
        if copy.is_file() and (seed, ("A", 1)) in evals and rd(copy) != evals[seed, ("A", 1)]:
            raise ValueError(f"I's copy of G's A1 evaluation differs (seed {seed})")
        if ok:
            complete.append(seed)
    return inv, evals, complete


def chars_from_receipt(receipt):
    if receipt is None:
        return None
    return json.loads(Path(receipt).read_text())["heldout_chars"]


def erosion(evals, seeds, chars):
    """samples[mode][unit][seed][gen][lang] = bootstrap rows (row 0 = full sample)."""
    samples = {m: {u: {s: {g: {} for g in GENS} for s in seeds} for u in UNITS} for m in MODES}
    counts = {m: {} for m in MODES}
    levels = {s: {g: {} for g in GENS} for s in seeds}
    for l in LANGS:
        u = evals[seeds[0], ("g0", 0)][l]["heldout_units"]
        with np.load(META / f"{l}.npz") as orig:
            for k in ("text_sha1", "tail", "stream_index"):
                np.testing.assert_array_equal(u[k], orig[k])
            tail = np.asarray(u["tail"], dtype=bool)
            complete = tail & orig["ends_with_eos"] & ~np.asarray(u["truncated"], dtype=bool)
        for (seed, _), ev in evals.items():
            if seed not in seeds:
                continue
            if ev[l]["heldout_units"] != u:
                raise ValueError("window mismatch across arms, generations or seeds")
            np.testing.assert_array_equal(ev[l]["tail"], tail)
            np.testing.assert_array_equal(ev[l]["doc_n"], u["n_targets"])
        n_chars = None
        if chars is not None:
            if chars[l]["n_bytes"] != list(u["n_bytes"]):
                raise ValueError(f"{l}: decoded held-out windows disagree with the evaluated byte counts")
            n_chars = np.asarray(chars[l]["n_chars"], float)
        for mode, mask in (("native", tail), ("jointly_complete", complete),
                           ("shared_window", np.ones(tail.sum(), dtype=bool))):
            counts[mode][l] = int(mask.sum())
            if not mask.any():
                continue
            shared = mode == "shared_window"
            field = "shared_tail_sum" if shared else "doc_sum"
            ix = draws(mask, l)
            dens = {"bits/byte": np.asarray(u["shared_tail_bytes" if shared else "n_bytes"], float) * LOG2}
            if not shared:
                dens["nats/token"] = np.asarray(u["n_targets"], float)
                if n_chars is not None:
                    dens["bits/char"] = n_chars * LOG2
            for seed in seeds:
                for g in GENS:
                    a, r = (np.asarray(evals[seed, (arm, g)][l][field], float) for arm in ("A", "R"))
                    diff = a - r
                    for unit, den in dens.items():
                        if den.shape != diff.shape or np.any(den <= 0):
                            raise ValueError("invalid document counts or denominator")
                        v = ratio(diff, den, ix)
                        if not np.isfinite(v).all():
                            raise ValueError("nonfinite document erosion")
                        samples[mode][unit][seed][g][l] = v
                    if not shared:
                        samples[mode]["relative"][seed][g][l] = ratio(diff, r, ix)
                        if mode == "native":
                            den = np.asarray(u["n_bytes"], float) * LOG2
                            levels[seed][g][l] = {"A_bpb": float(ratio(a, den, ix[:1])[0]),
                                                  "R_bpb": float(ratio(r, den, ix[:1])[0])}
    return samples, counts, levels


def through_origin(per_gen):
    """per_gen[g] -> vector; slope over g = 1..5 (analysis_v2.slope applied draw-wise)."""
    return slope(np.array([per_gen[g] for g in GENS]))


def summarize(unit_samples, seeds, scale):
    """Slopes, multiples, differences, per-generation multiples and gap shares, per seed and pooled."""
    rows = {f"s{s}": unit_samples[s] for s in seeds}
    rows["pooled"] = {g: {l: np.mean([unit_samples[s][g][l] for s in seeds], axis=0) for l in LANGS} for g in GENS}
    out = {}
    for name, per in rows.items():
        if not all(l in per[1] for l in LANGS):
            continue
        b = {l: through_origin({g: per[g][l] for g in GENS}) for l in LANGS}
        stable = bool(np.all(b["en"] > 0))
        r = {"slope": {l: interval(scale * b[l]) for l in LANGS},
             "english_slope_draws_nonpositive": int(np.sum(b["en"] <= 0)),
             "multiple": {l: interval(b[l] / b["en"]) if stable else None for l in LANGS},
             "multiple_differences": {f"{h}-{lo}": interval((b[h] - b[lo]) / b["en"]) if stable else None
                                      for h in PRIMARY for lo in LOWER},
             "erosion_by_generation": {str(g): {l: interval(scale * per[g][l]) for l in LANGS} for g in GENS}}
        r["multiple_by_generation"] = {}
        for g in GENS:
            ok = bool(np.all(per[g]["en"] > 0))
            r["multiple_by_generation"][str(g)] = {l: interval(per[g][l] / per[g]["en"]) if ok else None
                                                   for l in LANGS}
        share, step = {}, {}
        for l in LANGS[1:]:
            num, den = per[1][l] - per[1]["en"], per[5][l] - per[5]["en"]
            share[l] = interval(num / den) if np.all(den > 0) else {"estimate": float(num[0] / den[0])
                                                                     if den[0] > 0 else None, "ci": None,
                                                                     "undefined_draws": int(np.sum(den <= 0))}
            inc_l, inc_en = (per[5][l] - per[1][l]) / 4, (per[5]["en"] - per[1]["en"]) / 4
            step[l] = {"gen1_multiple": float(per[1][l][0] / per[1]["en"][0]),
                       "later_increment_multiple": float(inc_l[0] / inc_en[0]) if inc_en[0] != 0 else None,
                       "later_increment": float(scale * inc_l[0]), "english_later_increment": float(scale * inc_en[0])}
        r["gen1_share_of_gen5_gap"] = share
        r["step"] = step
        out[name] = r
    return out


def decide(pooled, counts, n_complete, ordering=True):
    if n_complete < 2:
        return {"status": "incomplete", "reason": "fewer than two complete seeds"}
    if not all(counts.values()):
        return {"status": "indeterminate", "reason": "a variety has no documents"}
    if pooled["english_slope_draws_nonpositive"]:
        return {"status": "indeterminate", "reason": "a pooled English slope draw is <= 0"}
    m = pooled["multiple"]
    checks = {f"{l}_multiple_gt_1.5": m[l]["estimate"] > 1.5 for l in PRIMARY}
    checks.update({f"{l}_ci_low_gt_1": m[l]["ci"][0] > 1 for l in PRIMARY})
    if ordering:
        checks.update({f"{k}_estimate_gt_0": d["estimate"] > 0 for k, d in pooled["multiple_differences"].items()})
    return {"status": "supported" if all(checks.values()) else "unmet", "checks": checks}


def apertus05(chars_ok=True):
    """Descriptive: Apertus-0.5B five-generation tail slopes (seeds 0, 1; Table 2's series) on the same draws."""
    out = {}
    per_seed = {}
    for key in ("0.5B|s0", "0.5B|s1"):
        base, seed = SERIES[key]
        a, r, G = load_lineage(base, seed)
        if G != 5:
            raise ValueError("Apertus-0.5B lineage is not five generations")
        rows = {}
        for l in LANGS:
            with np.load(META / f"{l}.npz") as z:
                zz = {k: z[k] for k in z.files}
            ix = draws(zz["tail"], l)
            D = sums(a, l, zz) - sums(r, l, zz)
            rows[l] = ratio(slope(D[1:]), zz["n_bytes"] * LOG2, ix)
        per_seed[key] = rows
        out[key] = {"slope_mbpb": {l: interval(1000 * v) for l, v in rows.items()},
                    "multiple": {l: interval(v / rows["en"]) for l, v in rows.items()}}
    pooled = {l: np.mean([per_seed[k][l] for k in per_seed], axis=0) for l in LANGS}
    out["pooled"] = {"slope_mbpb": {l: interval(1000 * v) for l, v in pooled.items()},
                     "multiple": {l: interval(v / pooled["en"]) for l, v in pooled.items()}}
    return out, pooled


def sample_descriptives(run_root, seeds):
    out = {}
    for seed in seeds:
        for gen, d in [(0, f"{C.QWEN05_PHASE}/qwen2.5-0.5b/gen0-default-s{seed}")] + [
                (g, f"{C.QWEN05LONG_PHASE}/qwen2.5-0.5b/A-s{seed}/gen{g}") for g in (1, 2, 3, 4)]:
            p = run_root / d
            rec = {}
            for name in ("synth_stats.json", "sample_stats.json", "vllm_finish.json"):
                if (p / name).is_file():
                    rec[name] = json.loads((p / name).read_text().replace("NaN", "null"))
            if not rec:
                continue
            ss, st = rec.get("synth_stats.json", {}), rec.get("sample_stats.json", {})
            out[f"s{seed}-gen{gen}"] = {
                "vllm_finish": rec.get("vllm_finish.json"),
                "capped_fraction": {l: st[l].get("capped_fraction") for l in LANGS if l in st},
                "rare_survival": {l: ss[l].get("rare_survival") for l in LANGS if l in ss},
                "rare_survival_control": {l: ss[l].get("rare_survival_control") for l in LANGS if l in ss},
                "distinct_2": {l: ss[l].get("distinct_2") for l in LANGS if l in ss}}
    return out


def main(run_root, collect_receipt=None):
    inv, evals, complete = inventory(run_root)
    result = {"addendum": "I", "phase": C.QWEN05LONG_PHASE, "inventory": inv, "complete_seeds": complete}
    if not complete:
        return {**result, "status": "incomplete", "primary": {"status": "incomplete"}}
    chars = chars_from_receipt(collect_receipt)
    samples, counts, levels = erosion(evals, complete, chars)
    units = {}
    for unit in UNITS:
        if not samples["native"][unit][complete[0]][1]:
            continue
        units[unit] = summarize(samples["native"][unit], complete, SCALE[unit])
    native = units["bits/byte"]
    primary = decide(native["pooled"], counts["native"], len(complete))
    sens = {}
    for mode in ("jointly_complete", "shared_window"):
        s = summarize(samples[mode]["bits/byte"], complete, 1000)
        sens[mode] = {**decide(s["pooled"], counts[mode], len(complete), ordering=False), "tail_counts": counts[mode],
                      "rows": s}
    ap, ap_pooled = apertus05()
    # Same draws, so the per-byte multiples compare paired across families (descriptive only).
    q = native["pooled"]
    bold = {}
    for l in LANGS[1:]:
        per_unit = {u: units[u]["pooled"]["multiple"][l] for u in units}
        bold[l] = bool(all(v is not None and v["estimate"] > 1 and v["ci"][0] > 1 for v in per_unit.values()))
    italic = {l: bool(q["multiple"][l]["ci"][0] <= 1 <= q["multiple"][l]["ci"][1]) for l in LANGS[1:]}
    r_shift = {f"s{s}": {l: max(abs(levels[s][g][l]["R_bpb"] - levels[s][1][l]["R_bpb"]) for g in GENS) * 1000
                         for l in LANGS} for s in complete}
    result.update({
        "status": primary["status"],
        "primary": {**primary, "rule": "pooled five-generation per-byte slope multiples: sw and hi_latn > 1.5 with "
                    "95% CI low > 1; sw-hi, sw-bn, hi_latn-hi, hi_latn-bn multiple differences > 0; >= 2 complete "
                    "seeds; indeterminate if any pooled English slope draw <= 0"},
        "native": native,
        "secondary": sens,
        "units": units,
        "table2_marks": {"bold_every_unit": bold, "italic_per_byte_ci_includes_1": italic,
                         "units_available": list(units)},
        "descriptive": {
            "levels_bpb_full_sample": {f"s{s}": {str(g): levels[s][g] for g in GENS} for s in complete},
            "R_max_shift_from_gen1_mbpb": r_shift,
            "apertus05_five_generation": ap,
            "qwen05_minus_apertus05_pooled_slope_mbpb": {
                l: interval(1000 * (through_origin({g: np.mean([samples["native"]["bits/byte"][s][g][l]
                                                                 for s in complete], axis=0) for g in GENS})
                                    - ap_pooled[l])) for l in LANGS},
            "samples": sample_descriptives(run_root, complete),
            "chars_available": chars is not None,
        },
    })
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, help="print JSON for this run tree instead of writing the release copy")
    ap.add_argument("--collect-receipt", type=Path, default=None,
                    help="I's collect receipt (held-out character counts); default: the released one")
    a = ap.parse_args()
    rec = a.collect_receipt
    if rec is None:
        found = sorted((AUDIT / "acl/qwen05long").glob("collect-*.json"))
        rec = found[-1] if found else None
    if a.run_root is not None:
        print(json.dumps(main(a.run_root, rec), indent=2, allow_nan=False))
    else:
        output("derived/qwen05_long_endpoints.json").write_text(
            json.dumps(main(RUNS, rec), indent=2, allow_nan=False) + "\n")
