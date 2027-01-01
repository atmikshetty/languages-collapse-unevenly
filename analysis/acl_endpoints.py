"""CPU-only registered addendum endpoints. Print JSON; archived evaluations are read-only."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import REPO as ROOT, RUNS  # noqa: E402,F401
from analysis_v2 import EV, LANGS, LOG2, META, SERIES, budget, draws, interval, ratio, rd, sums
from collapse import config as C


def matched(run_root):
    p = run_root / C.MATCHED_REAL / "apertus-0.5b/P2_R-s0/gen1/eval.json"
    replay = run_root / C.MATCHED_REAL / "native/apertus-0.5b/P2_R-s0/gen1/eval.json"
    missing = [str(cell.with_name(name).relative_to(run_root)) for cell in (replay, p)
               for name in ("train.json", "eval.json", "done.json") if not cell.with_name(name).is_file()]
    if missing:
        return {"status": "incomplete", "missing": missing, "supported": None}
    native = rd(EV["R30"].with_name("train.json"))
    for cell, recipe in ((replay, native["train_cfg"]), (p, asdict(C.PHASES[C.MATCHED_REAL].train))):
        t = rd(cell.with_name("train.json"))
        for k in ("gen", "arm", "model", "seed", "tokens_per_gen", "init", "mix_counts"):
            if t[k] != native[k]:
                raise ValueError(f"fresh real cell differs from native on {k}")
        if (t["phase"] != C.MATCHED_REAL or t["train_cfg"] != recipe
                or t["base_revision"] != C.APERTUS_REPLAY_REVISION):
            raise ValueError("wrong fresh R30 recipe or base")
    zs = {l: dict(np.load(META / f"{l}.npz")) for l in LANGS}
    result = budget(zs, p)
    cells = [rd(file) for file in (EV["R30"], replay, p)]
    result["replay_pair"] = {}
    for lang, z in zs.items():
        ix = draws(z["tail"], lang, n=2000)
        old, fresh, matched = [ratio(row, z["n_bytes"] * LOG2, ix) for row in sums(cells, lang, z)]
        result["replay_pair"][lang] = {
            "historical_native_bpb": interval(old), "fresh_native_bpb": interval(fresh),
            "fresh_matched_bpb": interval(matched), "matched_minus_native_bpb": interval(matched-fresh),
            "fresh_minus_historical_native_bpb": interval(fresh-old),
        }
    result["historical_comparison_conditional_on_reconstruction"] = True
    result["supported"] = all(result["languages"][l]["difference_ci97_5"][0] > 0 for l in ("sw", "hi_latn"))
    result["status"] = "supported" if result["supported"] else "unmet"
    return result


def family(run_root):
    p = C.PHASES[C.QWEN_PHASE]
    base = run_root / p.run_name / p.model
    inventory = {}
    evaluations = {}
    for seed in p.seeds:
        for g in range(p.generations + 1):
            for arm in (p.arms if g else ("shared",)):
                cell = f"{arm}-s{seed}/gen{g}" if g else f"gen0-default-s{seed}"
                folder = base / cell
                missing = [f for f in ("eval.json", "done.json") if not (folder / f).is_file()]
                inventory[cell] = {"missing": missing}
                if not missing:
                    evaluations[seed, g, arm] = rd(folder / "eval.json")
    if any(cell["missing"] for cell in inventory.values()):
        return {"status": "incomplete", "inventory": inventory, "all_four_pass": None,
                "primary": {f"g{g}_{l}": "incomplete" for g in (1, 2) for l in ("sw", "hi_latn")},
                "secondary": {"ordering": "incomplete", "initial_gap_share": "incomplete"},
                "sensitivity": {mode: {"status": "incomplete"}
                                for mode in ("jointly_complete", "shared_window")}}

    samples = {mode: {} for mode in ("native", "jointly_complete", "shared_window")}
    counts = {mode: {} for mode in samples}
    for l in LANGS:
        u = evaluations[p.seeds[0], 0, "shared"][l]["heldout_units"]
        with np.load(META / f"{l}.npz") as orig:
            for k in ("text_sha1", "tail", "stream_index"):
                np.testing.assert_array_equal(u[k], orig[k])
            tail = np.asarray(u["tail"], dtype=bool)
            complete = tail & orig["ends_with_eos"] & ~np.asarray(u["truncated"], dtype=bool)
        for ev in evaluations.values():
            row = ev[l]
            if row["heldout_units"] != u:
                raise ValueError("window mismatch across arms, seeds or generations")
            np.testing.assert_array_equal(row["tail"], tail)
            np.testing.assert_array_equal(row["doc_n"], u["n_targets"])
        for mode, mask in (("native", tail), ("jointly_complete", complete),
                           ("shared_window", np.ones(tail.sum(), dtype=bool))):
            counts[mode][l] = int(mask.sum())
            if not mask.any():
                continue
            shared = mode == "shared_window"
            den = np.asarray(u["shared_tail_bytes" if shared else "n_bytes"]) * LOG2
            ix = draws(mask, l)
            for g in (1, 2):
                for seed in p.seeds:
                    field = "shared_tail_sum" if shared else "doc_sum"
                    a, r = [evaluations[seed, g, arm][l][field] for arm in p.arms]
                    if np.shape(a) != den.shape or np.shape(r) != den.shape or np.any(den <= 0):
                        raise ValueError("invalid document counts or byte denominator")
                    value = ratio(np.subtract(a, r), den, ix)
                    if not np.isfinite(value).all():
                        raise ValueError("nonfinite document erosion")
                    samples[mode].setdefault((g, seed), {})[l] = value
    def summarize(mode):
        if not all(counts[mode].values()):
            return {"status": "indeterminate", "tail_counts": counts[mode], "all_four_pass": None}
        results = {}
        checks = {}
        ordering = {}
        for g in (1, 2):
            rows = {f"s{s}": samples[mode][g, s] for s in p.seeds}
            pooled = {l: np.mean([row[l] for row in rows.values()], axis=0) for l in LANGS}
            rows["pooled"] = pooled
            results[g] = {}
            for label, v in rows.items():
                stable = np.all(v["en"] > 0)
                multiples = {l: interval(x / v["en"]) if stable else None for l, x in v.items()}
                results[g][label] = {
                    "erosion_bpb": {l: interval(x) for l, x in v.items()},
                    "multiple": multiples,
                    "multiple_differences": {
                        f"{high}-{low}": interval((v[high] - v[low]) / v["en"]) if stable else None
                        for high in ("sw", "hi_latn") for low in ("bn", "hi")
                    },
                }
                if label == "pooled":
                    for l in ("sw", "hi_latn"):
                        m = multiples[l]
                        checks[f"g{g}_{l}"] = None if m is None else m["estimate"] > 1.5 and m["ci"][0] > 1
                    ordering[g] = {k: ("indeterminate" if diff is None else
                                       ("supported" if diff["estimate"] > 0 else "unmet"))
                                   for k, diff in results[g][label]["multiple_differences"].items()}
        shares = {}
        for l in LANGS[1:]:
            gap = [results[g]["pooled"]["erosion_bpb"][l]["estimate"]
                   - results[g]["pooled"]["erosion_bpb"]["en"]["estimate"] for g in (1, 2)]
            shares[l] = gap[0] / gap[1] if gap[1] > 0 else None
        passed = None if None in checks.values() else all(checks.values())
        return {"status": "indeterminate" if passed is None else ("supported" if passed else "unmet"),
                "tail_counts": counts[mode], "all_four_pass": passed, "generations": results,
                "g1_share_of_g2_gap": shares,
                "primary": {k: ("indeterminate" if v is None else ("supported" if v else "unmet"))
                            for k, v in checks.items()},
                "secondary": {"ordering": ordering,
                              "initial_gap_share": {l: ("indeterminate" if shares[l] is None else
                                                        ("supported" if shares[l] > .5 else "unmet"))
                                                    for l in ("sw", "hi_latn")}}}

    complete_result = summarize("jointly_complete")
    comparison = {}
    for g in (1, 2):
        references = {}
        for seed in p.seeds:
            root, _ = SERIES[f"1.5B|s{seed}"]
            a, r = [rd(root / f"{arm}-s{seed}/gen{g}/eval.json") for arm in p.arms]
            for lang in LANGS:
                if not counts["jointly_complete"][lang]:
                    continue
                u = evaluations[seed, g, "A"][lang]["heldout_units"]
                with np.load(META / f"{lang}.npz") as orig:
                    mask = orig["tail"] & orig["ends_with_eos"] & ~np.array(u["truncated"], dtype=bool)
                    for ev in (a, r):
                        np.testing.assert_array_equal(ev[lang]["doc_n"], orig["n_targets"])
                        np.testing.assert_array_equal(ev[lang]["tail"], orig["tail"])
                    references.setdefault(lang, []).append(ratio(
                        np.subtract(a[lang]["doc_sum"], r[lang]["doc_sum"]),
                        orig["n_bytes"] * LOG2, draws(mask, lang)))
        comparison[g] = {}
        for lang, values in references.items():
            aperture = np.mean(values, axis=0)
            qwen = np.mean([samples["jointly_complete"][g, seed][lang] for seed in p.seeds], axis=0)
            comparison[g][lang] = {"apertus_bpb": interval(aperture),
                                   "qwen_minus_apertus_bpb": interval(qwen - aperture)}
    complete_result["paired_family_comparison"] = comparison
    return {**summarize("native"), "inventory": inventory,
            "sensitivity": {"jointly_complete": complete_result, "shared_window": summarize("shared_window")}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("addendum", choices=("D", "E"))
    ap.add_argument("--run-root", type=Path, default=RUNS)
    args = ap.parse_args()
    print(json.dumps((matched if args.addendum == "D" else family)(args.run_root), indent=2, allow_nan=False))
