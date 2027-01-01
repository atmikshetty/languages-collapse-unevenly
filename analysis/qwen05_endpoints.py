"""Addendum G registered endpoints. CPU only.

    python analysis/qwen05_endpoints.py                       # writes results/derived/qwen05_endpoints.json
    python analysis/qwen05_endpoints.py --run-root RUN_ROOT   # prints JSON for another run tree (tests)

Reads results/runs/acl-qwen05-v1 (the nine Qwen2.5-0.5B cells), results/runs/main-small (the archived
Apertus-0.5B generation-1 cells, descriptive comparison), results/heldout/<lang>.npz and, for the descriptive
Addendum E contrast, results/audit/acl/qwen-retry-endpoints.json.

Same estimator, resampling and decision rule as Addendum E (scripts/acl_endpoints.py `family`), at
generation 1, pooled over every complete seed (at least two for a decision).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import AUDIT, RUNS, output  # noqa: E402
from analysis_v2 import LANGS, LOG2, META, SERIES, draws, interval, ratio, rd  # noqa: E402
from collapse import config as C  # noqa: E402

PRIMARY = ("sw", "hi_latn")
MODES = ("native", "jointly_complete", "shared_window")


def inventory(run_root):
    p = C.PHASES[C.QWEN05_PHASE]
    base = run_root / p.run_name / p.model
    inv, evals, complete = {}, {}, []
    for seed in p.seeds:
        ok = True
        for key, cell in (("g0", f"gen0-default-s{seed}"), ("A", f"A-s{seed}/gen1"), ("R", f"R-s{seed}/gen1")):
            missing = [f for f in ("eval.json", "done.json") if not (base / cell / f).is_file()]
            inv[cell] = {"missing": missing}
            if missing:
                ok = False
            else:
                evals[seed, key] = rd(base / cell / "eval.json")
        if ok:
            complete.append(seed)
    return base, inv, evals, complete


def erosion_samples(evals, seeds):
    """Per mode, seed and variety: bootstrap rows of per-byte tail erosion (row 0 = full sample)."""
    samples = {m: {s: {} for s in seeds} for m in MODES}
    counts = {m: {} for m in MODES}
    for l in LANGS:
        u = evals[seeds[0], "g0"][l]["heldout_units"]
        with np.load(META / f"{l}.npz") as orig:
            for k in ("text_sha1", "tail", "stream_index"):
                np.testing.assert_array_equal(u[k], orig[k])
            tail = np.asarray(u["tail"], dtype=bool)
            complete = tail & orig["ends_with_eos"] & ~np.asarray(u["truncated"], dtype=bool)
        for (seed, _), ev in evals.items():
            if seed not in seeds:
                continue
            if ev[l]["heldout_units"] != u:
                raise ValueError("window mismatch across arms or seeds")
            np.testing.assert_array_equal(ev[l]["tail"], tail)
            np.testing.assert_array_equal(ev[l]["doc_n"], u["n_targets"])
        for mode, mask in (("native", tail), ("jointly_complete", complete),
                           ("shared_window", np.ones(tail.sum(), dtype=bool))):
            counts[mode][l] = int(mask.sum())
            if not mask.any():
                continue
            shared = mode == "shared_window"
            den = np.asarray(u["shared_tail_bytes" if shared else "n_bytes"]) * LOG2
            ix = draws(mask, l)
            field = "shared_tail_sum" if shared else "doc_sum"
            for seed in seeds:
                a, r = evals[seed, "A"][l][field], evals[seed, "R"][l][field]
                if np.shape(a) != den.shape or np.shape(r) != den.shape or np.any(den <= 0):
                    raise ValueError("invalid document counts or byte denominator")
                value = ratio(np.subtract(a, r), den, ix)
                if not np.isfinite(value).all():
                    raise ValueError("nonfinite document erosion")
                samples[mode][seed][l] = value
    return samples, counts


def summarize(rows_by_seed, counts):
    if not all(counts.values()):
        return {"status": "indeterminate", "reason": "a variety has no documents", "tail_counts": counts}
    rows = {f"s{s}": v for s, v in rows_by_seed.items()}
    rows["pooled"] = {l: np.mean([v[l] for v in rows_by_seed.values()], axis=0) for l in LANGS}
    out = {}
    for name, v in rows.items():
        stable = bool(np.all(v["en"] > 0))
        out[name] = {
            "erosion_mbpb": {l: interval(1000 * x) for l, x in v.items()},
            "english_draws_nonpositive": int(np.sum(v["en"] <= 0)),
            "multiple": {l: interval(x / v["en"]) if stable else None for l, x in v.items()},
            "multiple_differences": {f"{hi}-{lo}": interval((v[hi] - v[lo]) / v["en"]) if stable else None
                                     for hi in PRIMARY for lo in ("hi", "bn")},
        }
    pooled = out["pooled"]
    checks = {l: None if pooled["multiple"][l] is None else
              (pooled["multiple"][l]["estimate"] > 1.5 and pooled["multiple"][l]["ci"][0] > 1) for l in PRIMARY}
    decision = None if None in checks.values() else all(checks.values())
    ordering = {k: "indeterminate" if d is None else ("supported" if d["estimate"] > 0 else "unmet")
                for k, d in pooled["multiple_differences"].items()}
    return {"status": "indeterminate" if decision is None else ("supported" if decision else "unmet"),
            "tail_counts": counts, "checks": {l: ("indeterminate" if c is None else ("supported" if c else "unmet"))
                                              for l, c in checks.items()},
            "ordering": ordering, "rows": out}


def apertus_comparison(evals, samples, seeds, counts):
    """Descriptive: pooled Qwen-0.5B minus archived Apertus-0.5B (main-small s0, s1) gen-1 erosion, same docs."""
    pair = [s for s in seeds if s in (0, 1)]
    if not pair:
        return {"status": "incomplete", "reason": "no complete Qwen seed in {0, 1}"}
    out = {"seeds": pair}
    for lang in LANGS:
        if not counts["jointly_complete"][lang]:
            continue
        refs = []
        for seed in pair:
            root, _ = SERIES[f"0.5B|s{seed}"]
            a, r = [rd(root / f"{arm}-s{seed}/gen1/eval.json") for arm in ("A", "R")]
            u = evals[seed, "A"][lang]["heldout_units"]
            with np.load(META / f"{lang}.npz") as orig:
                mask = orig["tail"] & orig["ends_with_eos"] & ~np.array(u["truncated"], dtype=bool)
                for ev in (a, r):
                    np.testing.assert_array_equal(ev[lang]["doc_n"], orig["n_targets"])
                    np.testing.assert_array_equal(ev[lang]["tail"], orig["tail"])
                refs.append(ratio(np.subtract(a[lang]["doc_sum"], r[lang]["doc_sum"]), orig["n_bytes"] * LOG2,
                                  draws(mask, lang)))
        apertus = np.mean(refs, axis=0)
        qwen = np.mean([samples["jointly_complete"][s][lang] for s in pair], axis=0)
        out[lang] = {"apertus_mbpb": interval(1000 * apertus), "qwen05_mbpb": interval(1000 * qwen),
                     "qwen_minus_apertus_mbpb": interval(1000 * (qwen - apertus))}
    return out


def descriptives(base, evals, seeds):
    e = AUDIT / "acl/qwen-retry-endpoints.json"
    e15 = json.loads(e.read_text())["generations"]["1"]["pooled"]["multiple"] if e.exists() else None
    g0 = {f"s{s}": {l: evals[s, "g0"][l]["nll_tail"] for l in LANGS} for s in seeds}
    finish = {}
    for s in seeds:
        f = base / f"gen0-default-s{s}" / "vllm_finish.json"
        finish[f"s{s}"] = json.loads(f.read_text()) if f.is_file() else None
    trains = {f"s{s}-{arm}": rd(base / cell / "train.json")["train_cfg"]["lr"]
              for s in seeds for arm, cell in (("A", f"A-s{s}/gen1"), ("R", f"R-s{s}/gen1"))}
    return {"qwen15_gen1_pooled_multiple_addendum_E": e15, "gen0_tail_nll_nats_per_token": g0,
            "gen0_vllm_finish": finish, "gen1_peak_lr": trains}


def main(run_root):
    base, inv, evals, complete = inventory(run_root)
    result = {"addendum": "G", "phase": C.QWEN05_PHASE, "inventory": inv, "complete_seeds": complete}
    if not complete:
        return {**result, "status": "incomplete", "primary": "incomplete"}
    samples, counts = erosion_samples(evals, complete)
    modes = {m: summarize(samples[m], counts[m]) for m in MODES}
    primary = modes["native"]
    status = primary["status"] if len(complete) >= 2 else "incomplete"
    result.update({
        "status": status,
        "primary": {"status": status, "checks": primary.get("checks"), "rule": "pooled M > 1.5 and CI low > 1 for sw "
                    "and hi_latn at generation 1; >= 2 complete seeds"},
        "secondary": {"ordering": primary.get("ordering") if len(complete) >= 2 else "incomplete",
                      "jointly_complete": {**modes["jointly_complete"],
                                           "status": modes["jointly_complete"]["status"] if len(complete) >= 2
                                           else "incomplete",
                                           "paired_apertus05_comparison": apertus_comparison(evals, samples, complete,
                                                                                             counts)}},
        "sensitivity": {"shared_window": {**modes["shared_window"],
                                          "status": modes["shared_window"]["status"] if len(complete) >= 2
                                          else "incomplete"}},
        "native": primary,
        "descriptive": descriptives(base, evals, complete),
    })
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, help="print JSON for this run tree instead of writing the release copy")
    args = ap.parse_args()
    if args.run_root is not None:
        print(json.dumps(main(args.run_root), indent=2, allow_nan=False))
    else:
        output("derived/qwen05_endpoints.json").write_text(json.dumps(main(RUNS), indent=2, allow_nan=False) + "\n")
