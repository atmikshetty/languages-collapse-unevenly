"""Addendum J registered endpoints. CPU only.

    python analysis/qwen3b_endpoints.py                       # writes results/derived/qwen3b_endpoints.json
    python analysis/qwen3b_endpoints.py --run-root RUN_ROOT   # prints JSON for another run tree (tests)

Reads results/runs/acl-qwen3b-v1 (Qwen2.5-3B; Qwen Research License: per-document losses and summaries only),
results/runs/acl-qwen-v1 and acl-qwen05-v1 (the size trend), results/heldout/<lang>.npz, and for the published
cross-checks results/derived/qwen05_endpoints.json and results/audit/acl/qwen-retry-endpoints.json.

Same estimator, resampling and decision rule as Addenda E and G at generation 1 (G's analysis/qwen05_endpoints.py),
pooled over every complete seed. Differs from G only as registered: a decision is made with one complete seed
(labelled single-seed), there is no Apertus 3B comparison, and the Qwen 0.5B -> 1.5B -> 3B size trend is
reported descriptively, recomputed from E's and G's evaluation files with this same estimator.

The release copy is J as reported: J's own cells, seed 0 (J's seed rule admitted no further seed). Addendum K later
ran seed 1 into the same run directory, so the default run reads a copy of the seed-0 cells only; the registered
analysis itself (``main``) is unchanged, and K's pooled analysis is analysis/seeds_k_endpoints.py.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import AUDIT, RUNS, output, upstream  # noqa: E402
from analysis_v2 import LANGS, LOG2, META, draws, interval, ratio, rd  # noqa: E402
from collapse import config as C  # noqa: E402

PRIMARY = ("sw", "hi_latn")
MODES = ("native", "jointly_complete", "shared_window")


def inventory(base, seeds):
    inv, evals, complete = {}, {}, []
    for seed in seeds:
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
    return inv, evals, complete


def erosion_samples(evals, seeds):
    """Per mode, seed and variety: bootstrap rows of per-byte tail erosion (row 0 = full sample). As G."""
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


def rows_summary(rows_by_seed):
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
    return out


def summarize(rows_by_seed, counts):
    if not all(counts.values()):
        return {"status": "indeterminate", "reason": "a variety has no documents", "tail_counts": counts}
    out = rows_summary(rows_by_seed)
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


def size_series(phase_name, seeds):
    """Native generation-1 rows for one Qwen size from its collected evaluation files (same estimator)."""
    p = C.PHASES[phase_name]
    base = RUNS / p.run_name / p.model
    _, evals, complete = inventory(base, seeds)
    if not complete:
        return None
    samples, _ = erosion_samples(evals, complete)
    rows = rows_summary(samples["native"])
    keep = ("erosion_mbpb", "multiple", "english_draws_nonpositive")
    return {"model": p.model, "seeds": complete, "peak_lr": p.train.lr,
            "pooled": {k: rows["pooled"][k] for k in keep},
            "s0": {k: rows["s0"][k] for k in keep} if "s0" in rows else None}


def size_trend(j_native):
    """Exploratory, descriptive: Qwen 0.5B (G, A100, lr 3e-5) -> 1.5B (E, H100, lr 2e-5) -> 3B (J, A100, lr 2e-5)."""
    out = {"note": "descriptive only; size, GPU, learning rate and seed counts differ across addenda"}
    for key, phase, seeds, gpu in (("0.5B", C.QWEN05_PHASE, (0, 1, 2), "A100-80GB"),
                                   ("1.5B", C.QWEN_PHASE, (0, 1), "H100")):
        s = size_series(phase, seeds)
        out[key] = None if s is None else {**s, "gpu": gpu}
    keep = ("erosion_mbpb", "multiple", "english_draws_nonpositive")
    out["3B"] = {"model": "qwen2.5-3b", "seeds": [int(k[1:]) for k in j_native["rows"] if k != "pooled"],
                 "peak_lr": C.PHASES[C.QWEN3B_PHASE].train.lr, "gpu": "A100-80GB",
                 "pooled": {k: j_native["rows"]["pooled"][k] for k in keep},
                 "s0": {k: j_native["rows"]["s0"][k] for k in keep} if "s0" in j_native["rows"] else None}
    # Cross-check against the published E and G endpoint files (same estimator, same draws).
    checks = {}
    g = upstream("derived/qwen05_endpoints.json")
    if g.exists() and out["0.5B"]:
        checks["0.5B_matches_addendum_G"] = (json.loads(g.read_text())["native"]["rows"]["pooled"]["multiple"]
                                             == out["0.5B"]["pooled"]["multiple"])
    e = AUDIT / "acl/qwen-retry-endpoints.json"
    if e.exists() and out["1.5B"]:
        checks["1.5B_matches_addendum_E"] = (json.loads(e.read_text())["generations"]["1"]["pooled"]["multiple"]
                                             == out["1.5B"]["pooled"]["multiple"])
    out["published_crosscheck"] = checks
    return out


def descriptives(base, evals, seeds):
    g0 = {f"s{s}": {l: evals[s, "g0"][l]["nll_tail"] for l in LANGS} for s in seeds}
    finish, trains = {}, {}
    for s in seeds:
        f = base / f"gen0-default-s{s}" / "vllm_finish.json"
        finish[f"s{s}"] = json.loads(f.read_text()) if f.is_file() else None
        for arm, cell in (("g0", f"gen0-default-s{s}"), ("A", f"A-s{s}/gen1"), ("R", f"R-s{s}/gen1")):
            t = rd(base / cell / "train.json")
            trains[f"s{s}-{arm}"] = {"lr": t["train_cfg"]["lr"], "grad_ckpt": t["train_cfg"].get("grad_ckpt", False),
                                     "micro_batch_cfg": t["train_cfg"]["micro_batch"],
                                     "micro_batch_used": t["train"]["micro_batch"], "steps": t["train"]["steps"],
                                     "tok_per_s": t["train"]["tok_per_s"], "train_s": t.get("train_s")}
    return {"gen0_tail_nll_nats_per_token": g0, "gen0_vllm_finish": finish, "training": trains}


def main(run_root):
    p = C.PHASES[C.QWEN3B_PHASE]
    base = run_root / p.run_name / p.model
    inv, evals, complete = inventory(base, p.seeds)
    result = {"addendum": "J", "phase": C.QWEN3B_PHASE, "inventory": inv, "complete_seeds": complete,
              "single_seed": len(complete) == 1}
    if not complete:
        return {**result, "status": "incomplete", "primary": {"status": "incomplete"}}
    samples, counts = erosion_samples(evals, complete)
    modes = {m: summarize(samples[m], counts[m]) for m in MODES}
    primary = modes["native"]
    label = "single-seed" if len(complete) == 1 else f"{len(complete)} seeds"
    result.update({
        "status": primary["status"],
        "primary": {"status": primary["status"], "label": label, "checks": primary.get("checks"),
                    "rule": "pooled M > 1.5 and CI low > 1 for sw and hi_latn at generation 1; decision on all "
                            ">= 1 complete seeds, single-seed labelled"},
        "secondary": {"ordering": primary.get("ordering"),
                      "jointly_complete": modes["jointly_complete"]},
        "sensitivity": {"shared_window": modes["shared_window"]},
        "native": primary,
        "descriptive": descriptives(base, evals, complete),
        "exploratory_size_trend": size_trend(primary) if "rows" in primary else None,
    })
    return result


def j_cells(run_root, dst):
    """Copy J's own cells (seed 0) from ``run_root`` into ``dst``; returns ``dst``."""
    p = C.PHASES[C.QWEN3B_PHASE]
    shutil.copytree(Path(run_root) / p.run_name, Path(dst) / p.run_name,
                    ignore=lambda _, names: [n for n in names if n.endswith("-s1")])
    return Path(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, help="print JSON for this run tree instead of writing the release copy")
    args = ap.parse_args()
    if args.run_root is not None:
        print(json.dumps(main(args.run_root), indent=2, allow_nan=False))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            reported = main(j_cells(RUNS, tmp))
        output("derived/qwen3b_endpoints.json").write_text(json.dumps(reported, indent=2, allow_nan=False) + "\n")
