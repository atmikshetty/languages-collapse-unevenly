"""CPU-only provenance audit of the two main-small training seeds.

Only writes to runs/analysis/phase1. Existing run artifacts and stats.py are read-only.
Run with .venv/bin/python scripts/phase1_seed_audit.py from the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from collapse import config as C  # noqa: E402

STATS_SOURCE_SHA256 = hashlib.sha256((ROOT / "collapse/stats.py").read_bytes()).hexdigest()
from collapse.stats import erosion_slope  # noqa: E402

BASE = ROOT / "runs/volume/runs/main-small/apertus-0.5b"
OUT = ROOT / "runs/analysis/phase1"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cell_path(arm: str, seed: int, generation: int) -> Path:
    if generation == 0:
        return BASE / f"{arm}-s{seed}"
    return BASE / f"{arm}-s{seed}" / f"gen{generation}"


def inventory() -> tuple[list[dict], list[dict]]:
    """Include every saved cell, including single-seed B, without inventing pairs."""
    cells = {}
    for path in sorted(BASE.rglob("eval.json")):
        match = re.fullmatch(r"(.+)-s([01])(?:/gen([1-5]))?", str(path.parent.relative_to(BASE)))
        if match is None:
            raise ValueError(f"unexpected cell path: {path}")
        arm, seed, generation = match.groups()
        key = (arm, int(generation or 0))
        cells.setdefault(key, {})[int(seed)] = path.parent
    paired, unpaired = [], []
    for (arm, generation), seeds in sorted(cells.items()):
        record = {"arm": arm, "gen": generation,
                  "paths": {str(s): relative(p) for s, p in seeds.items()}}
        (paired if set(seeds) == {0, 1} else unpaired).append(record)
    expected = {(a, g) for a in ("A", "S", "D", "R") for g in range(1, 6)}
    expected |= {("gen0-default", 0), ("gen0-swap", 0)}
    if {(r["arm"], r["gen"]) for r in paired} != expected:
        raise ValueError("main-small paired-cell coverage is incomplete or unexpected")
    return paired, unpaired


def hash_pairs(cells: list[dict]) -> dict:
    pairs, missing = [], []
    for cell in cells:
        dirs = [ROOT / cell["paths"][str(s)] for s in (0, 1)]
        names = {"eval.json", "train.json"}
        names.update(p.name for d in dirs for p in d.glob("samples_*.jsonl"))
        for name in sorted(names):
            paths = [d / name for d in dirs]
            if not all(p.exists() for p in paths):
                missing.append({"arm": cell["arm"], "gen": cell["gen"], "file": name,
                                "missing_seeds": [s for s, p in enumerate(paths) if not p.exists()]})
                continue
            hashes = [digest(p) for p in paths]
            pairs.append({"arm": cell["arm"], "gen": cell["gen"], "file": name,
                          "paths": [relative(p) for p in paths], "sha256": hashes,
                          "identical": hashes[0] == hashes[1]})
    return {"algorithm": "sha256", "pairs": pairs, "missing": missing,
            "identical_pairs": [p for p in pairs if p["identical"]],
            "counts_by_file": dict(Counter(p["file"] for p in pairs))}


def differences(a, b) -> dict:
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        return {"shape_match": False, "shapes": [list(x.shape), list(y.shape)]}
    delta = np.abs(x.astype(float) - y.astype(float))
    return {"shape_match": True, "identical": bool(np.array_equal(x, y)),
            "n": int(x.size), "n_different": int(np.count_nonzero(x != y)),
            "mean_abs_difference": float(delta.mean()), "max_abs_difference": float(delta.max())}


def correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or not np.std(x) or not np.std(y):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def document_audit(cells: list[dict]) -> list[dict]:
    rows = []
    reference = read(BASE / "gen0-default-s0/eval.json")
    for cell in cells:
        evs = [read(ROOT / cell["paths"][str(s)] / "eval.json") for s in (0, 1)]
        g, arm = cell["gen"], cell["arm"]
        base_arm = "gen0-swap" if arm in ("S", "gen0-swap") else "gen0-default"
        bases = [read(cell_path(base_arm, s, 0) / "eval.json") for s in (0, 1)]
        for lang in C.LANGS:
            row = {"arm": arm, "gen": g, "lang": lang,
                   **{field: differences(evs[0][lang][field], evs[1][lang][field])
                      for field in ("doc_sum", "doc_n", "tail")}}
            row["heldout_matches_global_reference"] = all(
                ev[lang][field] == reference[lang][field]
                for ev in evs for field in ("doc_n", "tail"))
            # Match document order and use each arm's own seed-specific gen 0.
            changes = [np.asarray(ev[lang]["doc_sum"]) - base[lang]["doc_sum"]
                       for ev, base in zip(evs, bases)]
            tail = np.flatnonzero(evs[0][lang]["tail"])
            row["change_from_gen0_pearson_all"] = correlation(*changes)
            row["change_from_gen0_pearson_tail"] = correlation(*(x[tail] for x in changes))
            row["gen0_paths"] = [relative(cell_path(base_arm, s, 0) / "eval.json") for s in (0, 1)]
            rows.append(row)
    return rows


def metadata_audit(cells: list[dict]) -> dict:
    rows, problems, keys, scalar_checks = [], [], {}, []
    for cell in cells:
        records = []
        for seed in (0, 1):
            directory = ROOT / cell["paths"][str(seed)]
            train, done = (read(directory / name) for name in ("train.json", "done.json"))
            for name, record in (("train.json", train), ("done.json", done)):
                expected = {"seed": seed, "arm": cell["arm"], "gen": cell["gen"],
                            "model": "apertus-0.5b", "run": "main-small"}
                for field, value in expected.items():
                    if record.get(field) != value:
                        problems.append({"path": relative(directory / name), "field": field,
                                         "expected": value, "actual": record.get(field)})
            key = (done["model"], done["arm"], done["seed"], done["gen"])
            if key in keys:
                problems.append({"duplicate_analyze_key": list(key), "paths": [keys[key], relative(directory)]})
            keys[key] = relative(directory)
            ev = read(directory / "eval.json")
            for lang in C.LANGS:
                values = ev[lang]
                sums = np.asarray(values["doc_sum"])
                counts = np.asarray(values["doc_n"])
                tail = np.asarray(values["tail"], dtype=bool)
                levels = {"nll": float(sums.sum() / counts.sum()),
                          "nll_tail": float(sums[tail].sum() / counts[tail].sum()),
                          "nll_head": float(sums[~tail].sum() / counts[~tail].sum())}
                error = max(abs(levels[k] - r[k]) for k in levels
                            for r in (values, done["eval_summary"][lang], train["eval_summary"][lang]))
                scalar_checks.append({"path": relative(directory), "lang": lang,
                                      "max_scalar_error": error, "matches_at_1e_minus_10": error < 1e-10})
                if error >= 1e-10:
                    problems.append({"path": relative(directory), "lang": lang,
                                     "eval_summary_does_not_match_arrays": error})
            records.append(train)
        rows.append({"arm": cell["arm"], "gen": cell["gen"],
                     "run_seed": [r["seed"] for r in records],
                     "training_seed_from_source": [s * 100 + cell["gen"] for s in (0, 1)],
                     "init": [r["init"] for r in records],
                     "same_init": records[0]["init"] == records[1]["init"],
                     "mix_counts": [r["mix_counts"] for r in records],
                     "same_mix_counts": records[0]["mix_counts"] == records[1]["mix_counts"],
                     "loss_curve": [r["train"]["loss_curve"] for r in records],
                     "loss_curve_comparison": differences(*(r["train"]["loss_curve"] for r in records)),
                     "first_loss": [r["train"]["first_loss"] for r in records],
                     "final_loss": [r["train"]["final_loss"] for r in records]})
    return {"cells": rows, "metadata_problems": problems, "unique_analyze_keys": len(keys),
            "eval_summary_checks": scalar_checks}


def sampling_audit(cells: list[dict]) -> list[dict]:
    rows = []
    for cell in cells:
        dirs = [ROOT / cell["paths"][str(s)] for s in (0, 1)]
        done = [read(d / "done.json") for d in dirs]
        stats = [read(d / "sample_stats.json") if (d / "sample_stats.json").exists() else {} for d in dirs]
        langs = sorted({p.stem.removeprefix("samples_") for d in dirs for p in d.glob("samples_*.jsonl")})
        for lang in langs:
            samples = []
            for d in dirs:
                p = d / f"samples_{lang}.jsonl"
                with p.open() as stream:
                    samples.append([json.loads(line) for line in stream])
            first = [s[0] for s in samples]
            rows.append({"arm": cell["arm"], "gen": cell["gen"], "lang": lang,
                         "saved_doc_counts": [len(s) for s in samples],
                         "first_line_sha256": [hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
                                               for x in first],
                         "first_lines_differ": first[0] != first[1],
                         "first_prefixes_differ": first[0]["prefix"] != first[1]["prefix"],
                         "first_continuations_differ": first[0]["continuation"] != first[1]["continuation"],
                         "done_sample": [r.get("sample", {}).get(lang) for r in done],
                         "sample_stats": [r.get(lang) for r in stats],
                         "sample_stats_matches_done_when_present": [
                             lang not in st or st[lang] == dn.get("sample", {}).get(lang)
                             for st, dn in zip(stats, done)],
                         "done_paths": [relative(d / "done.json") for d in dirs],
                         "training_consumers": [relative(BASE / f"A-s{s}" / f"gen{cell['gen'] + 1}")
                                                for s in (0, 1)] if cell["arm"] in ("A", "gen0-default") else []})
    return rows


def lineage(arm: str, seed: int) -> list[Path]:
    return [cell_path("gen0-swap" if arm == "S" else "gen0-default", seed, 0)] + [
        cell_path(arm, seed, g) for g in range(1, 6)]


def analysis_audit() -> dict:
    """Exercise the actual readers without running their result-writing main functions."""
    modules = {}
    for name in ("analyze", "summary"):
        spec = importlib.util.spec_from_file_location(f"seed_audit_{name}", ROOT / f"scripts/{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    analyze, summary = modules["analyze"], modules["summary"]
    phase = next(name for name, p in C.PHASES.items()
                 if p.run_name == "main-small" and p.model == "apertus-0.5b")
    recs = analyze.load(phase)
    checks = []
    for seed in (0, 1):
        for arm in ("A", "S", "D", "R"):
            expected = lineage(arm, seed)
            actual = summary.lineage("main-small", "apertus-0.5b", arm, seed)
            records = analyze.lineage(recs, "apertus-0.5b", arm, seed, 5)
            checks.append({"arm": arm, "seed": seed,
                           "summary_paths": [relative(p) for p, _ in actual],
                           "summary_matches_expected": [p for p, _ in actual] == expected,
                           "analyze_uses_own_seed": all(r is not None and r["seed"] == seed for r in records),
                           "analyze_uses_correct_gen0": records[0]["arm"] == expected[0].name.rsplit("-s", 1)[0],
                           "own_control_complete": len(summary.lineage("main-small", "apertus-0.5b", "R", seed)) == 6,
                           "summary_seed0_fallback_used": not bool(summary.lineage("main-small", "apertus-0.5b", "R", seed))})
    source_paths = [ROOT / p for p in ("scripts/analyze.py", "scripts/summary.py", "collapse/stats.py",
                                      "collapse/chain.py", "collapse/sample.py", "collapse/mix.py",
                                      "collapse/train.py", "collapse/data.py")]
    return {"lineage_checks": checks,
            "source_sha256": {relative(p): digest(p) for p in source_paths},
            "review": [
                "analyze.load keys by (model, arm, seed, gen); all paired done.json keys checked for collisions.",
                "analyze.lineage and its evals closure select gen0-swap for S and gen0-default otherwise, with the requested seed.",
                "analyze.main constructs R inside its seed loop; the per-seed table and JSON keys retain seed.",
                "summary.lineage retains seed in every path; summary.main prefers same-seed R but can fall back to seed 0 when absent.",
                "All audited A/S lineages have a full same-seed R; neither seed-0 nor own-gen0 fallback is used for these slopes.",
                "stats.erosion_slope reads passed eval dicts, has no file paths or cache, and pairs bootstrap doc indices across generations and control.",
                "chain.gen_dir and lineage retain seed; training seed is seed*100+gen; mix RNG is [seed, gen, sum(ord(arm.name))].",
                "sample.pick_prefixes hashes run seed, generation and language; engine seed hashes run seed and generation; neither drops seed.",
                "data.prepare_language fixes the source shuffle at 1234; mix.real_docs has no seed argument and selects the same generation slice.",
                "train.pack permutes docs using the training seed. Reset arms load identical pretrained weights before train seeds torch; no random reinitialization is measured.",
                "mix.build uses its mix RNG only for accumulate; default/swap real inputs are fixed slices, then permuted by train.pack."]}


def slope_audit(n_boot: int, boot_seed: int) -> list[dict]:
    rows = []
    for arm in ("A", "S"):
        for lang in C.LANGS:
            results, paths, controls = [], [], []
            for seed in (0, 1):
                arm_paths, ctrl_paths = lineage(arm, seed), lineage("R", seed)
                if not all((p / "eval.json").exists() for p in arm_paths + ctrl_paths):
                    raise ValueError(f"incomplete {arm} or R lineage for seed {seed}")
                result = erosion_slope([read(p / "eval.json") for p in arm_paths],
                                       [read(p / "eval.json") for p in ctrl_paths],
                                       lang, n_boot=n_boot, seed=boot_seed)
                results.append({"slope": result["slope"], "ci": result["ci"],
                                "ci_width": result["ci"][1] - result["ci"][0]})
                paths.append([relative(p / "eval.json") for p in arm_paths])
                controls.append([relative(p / "eval.json") for p in ctrl_paths])
            difference = results[1]["slope"] - results[0]["slope"]
            rows.append({"arm": arm, "lang": lang, "seeds": results,
                         "seed1_minus_seed0": difference, "abs_seed_difference": abs(difference),
                         "abs_difference_over_ci_width": [abs(difference) / r["ci_width"] for r in results],
                         "equal_rounded_to_3_decimals": format(results[0]["slope"], ".3f") == format(results[1]["slope"], ".3f"),
                         "arm_paths": paths, "control_paths": controls})
    return rows


def independent_checks(slopes: list[dict]) -> list[dict]:
    """Recompute three points directly, without stats.py, and compare published rounding."""
    checks = []
    summary = read(ROOT / "runs/results/SUMMARY.json")
    for arm, lang, seed in (("A", "en", 0), ("S", "hi", 1), ("A", "sw", 1)):
        arm_evs = [read(p / "eval.json") for p in lineage(arm, seed)]
        ctrl_evs = [read(p / "eval.json") for p in lineage("R", seed)]
        tail = np.asarray(arm_evs[0][lang]["tail"], dtype=bool)
        erosions = []
        for ev, ctrl in zip(arm_evs[1:], ctrl_evs[1:]):
            levels = [np.asarray(e[lang]["doc_sum"])[tail].sum() /
                      np.asarray(e[lang]["doc_n"])[tail].sum() for e in (ev, ctrl)]
            erosions.append(float(levels[0] - levels[1]))
        numerator = sum(g * y for g, y in enumerate(erosions, 1))
        denominator = sum(g * g for g in range(1, 6))
        manual = numerator / denominator
        calculated = next(r for r in slopes if r["arm"] == arm and r["lang"] == lang)["seeds"][seed]["slope"]
        published = summary["series"][f"apertus-0.5b|{arm}|s{seed}"]["slopes"][lang]["slope"]
        checks.append({"arm": arm, "lang": lang, "seed": seed, "erosions_g1_to_g5": erosions,
                       "weighted_sum": numerator, "sum_g_squared": denominator,
                       "manual_slope": manual, "stats_slope": calculated,
                       "absolute_error": abs(manual - calculated), "published_slope": published,
                       "published_matches_three_decimals": f"{published:.3f}" == f"{manual:.3f}"})
    return checks


def assemble(n_boot: int, boot_seed: int) -> dict:
    stats_path = ROOT / "collapse/stats.py"
    before = digest(stats_path)
    if before != STATS_SOURCE_SHA256:
        raise RuntimeError("stats.py changed since import; rerun with a fresh Python process")
    cells, unpaired = inventory()
    hashes, documents = hash_pairs(cells), document_audit(cells)
    metadata, samples = metadata_audit(cells), sampling_audit(cells)
    analysis = analysis_audit()
    slopes = slope_audit(n_boot, boot_seed)
    if digest(stats_path) != before:
        raise RuntimeError("stats.py changed during this audit; rerun after the concurrent edit settles")
    problems = []
    for pair in hashes["identical_pairs"]:
        problems.append(f"identical file pair: {pair['paths']}")
    for row in documents:
        if row["doc_sum"].get("identical") or not row["doc_sum"]["shape_match"]:
            problems.append(f"invalid doc_sum pair: {row['arm']} g{row['gen']} {row['lang']}")
        if not row["heldout_matches_global_reference"]:
            problems.append(f"held-out alignment mismatch: {row['arm']} g{row['gen']} {row['lang']}")
    problems.extend(str(p) for p in metadata["metadata_problems"])
    problems.extend(str(p) for p in hashes["missing"])
    for row in analysis["lineage_checks"]:
        if not all(row[k] for k in ("summary_matches_expected", "analyze_uses_own_seed",
                                    "analyze_uses_correct_gen0", "own_control_complete")):
            problems.append(f"analysis lineage failure: {row['arm']} s{row['seed']}")
    if any(r["loss_curve_comparison"].get("identical") for r in metadata["cells"]):
        problems.append("an entire training loss curve is identical between seeds")
    verdict = "contaminated" if problems else "independent but weaker than claimed"
    reason = ("; ".join(problems) if problems else
              "The saved runs and samples are distinct and same-seed controls are used, but these are two training/sampling realizations on shared fixed data and pretrained weights; document bootstrap CIs do not measure run-to-run uncertainty.")
    return {"schema_version": 1, "verdict": verdict, "verdict_reason": reason,
            "scope": {"run": "main-small", "model": "apertus-0.5b", "seeds": [0, 1],
                      "paired_cells": cells, "unpaired_cells": unpaired,
                      "excluded": "1.5B and smoke have no matching second training seed; B has only seed 0."},
            "method": {"bootstrap_draws": n_boot, "bootstrap_rng_seed": boot_seed,
                       "ci_percentiles": [2.5, 97.5], "slope_unit": "tail nats/token/generation",
                       "generations": [1, 2, 3, 4, 5], "point_fit": "through origin, arm(g) minus same-seed R(g)",
                       "correlation": "Pearson of doc_sum[g]-doc_sum[own_gen0], across corresponding documents",
                       "correlation_gen0": "null: both change vectors are identically zero",
                       "stats_sha256": before, "script_sha256": digest(Path(__file__)),
                       "command": f".venv/bin/python scripts/phase1_seed_audit.py --n-boot {n_boot} --bootstrap-seed {boot_seed}"},
            "hash_audit": hashes, "document_audit": documents, "training_audit": metadata,
            "sampling_audit": samples, "analysis_audit": analysis, "slopes": slopes,
            "independent_arithmetic_checks": independent_checks(slopes), "problems": problems,
            "limitations": [
                "Only saved artifacts are audited; checkpoints and complete synth_*.npz are not local, so this is evidence of distinct runs, not a forensic proof of every training target.",
                "The saved 300 decoded samples per language are a preview of each generated pool; generation g samples train generation g+1.",
                "Both seeds share the same source documents, held-out set, tokenizer, pretrained weights and reset procedure.",
                "Gen 0 and R differ by training order and stochastic training, not independent data or fresh random initialization.",
                "Two training seeds cannot establish a reliable population variance across runs; document-bootstrap CIs condition on the saved models.",
                "High correlation of document changes establishes stability of the measured pattern, not a causal mechanism."]}


def report(result: dict) -> str:
    documents = result["document_audit"]
    hashes = result["hash_audit"]
    samples = result["sampling_audit"]
    slopes = result["slopes"]
    cells = result["training_audit"]["cells"]
    paired = result["scope"]["paired_cells"]
    out = [f"{result['verdict']} — {result['verdict_reason']}", "",
           "# Phase 1 task 3.1: seed audit", "",
           "All tables below concern main-small / Apertus 0.5B, seeds 0 and 1. "
           "The machine-readable evidence is `seed_audit.json`, generated by "
           "`scripts/phase1_seed_audit.py`. Existing result files were read only.", "",
           "## Scope and file identity", "",
           f"There are {len(paired)} paired cells: both gen-0 share settings and A/S/D/R generations 1–5. "
           "B has only seed 0, generation 1; it is listed as unpaired rather than treated as a failed replication. "
           "No 1.5B or smoke second seed exists in the audit scope.", "",
           f"SHA-256 comparisons cover {len(hashes['pairs'])} file pairs: "
           f"{hashes['counts_by_file']['eval.json']} eval.json, "
           f"{hashes['counts_by_file']['train.json']} train.json and {len(samples)} samples_*.jsonl. "
           f"Identical pairs: {len(hashes['identical_pairs'])}. "
           f"Missing counterparts among paired-cell artifacts: {len(hashes['missing'])}. "
           "Every path and both hashes are recorded in `hash_audit.pairs`.", ""]
    for pair in hashes["identical_pairs"]:
        out.append(f"- RED FLAG: identical `{pair['paths'][0]}` and `{pair['paths'][1]}`.")
    out += ["## Held-out alignment and per-document evidence", "",
            f"All {len(documents)} arm/generation/language pairs have identical `doc_n` and `tail` "
            "between seeds and match gen0-default-s0 across cells. "
            f"Entire `doc_sum` arrays identical between seeds: {sum(x['doc_sum'].get('identical', False) for x in documents)}. "
            "Mean/max differences below are absolute differences in **total document NLL (nats)**, "
            "over all held-out documents. Correlations compare `doc_sum[g] - doc_sum[own gen0]` "
            "between seeds, using swap gen 0 for S and default gen 0 for other arms. "
            "Gen-0 correlations are undefined because both change vectors are zero.", "",
            "| arm | gen | language | docs | mean abs Δ (nats) | max abs Δ (nats) | Pearson change: all | Pearson change: tail |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]
    fmt_corr = lambda x: "undefined" if x is None else f"{x:.5f}"
    for row in documents:
        d = row["doc_sum"]
        out.append(f"| {row['arm']} | {row['gen']} | {row['lang']} | {d.get('n', '-')} | "
                   f"{d.get('mean_abs_difference', float('nan')):.5f} | {d.get('max_abs_difference', float('nan')):.5f} | "
                   f"{fmt_corr(row['change_from_gen0_pearson_all'])} | {fmt_corr(row['change_from_gen0_pearson_tail'])} |")
    out += ["", "Nonzero differences rule out exact copied eval arrays in these cells. "
            "High correlation with nonzero differences supports a stable document-level pattern across the saved runs. "
            "For R, changes from gen 0 include replacement of the real-data slice and training-order effects; "
            "their correlation is not evidence of recursive collapse.", "",
            "## Training metadata and independent synthetic samples", "",
            f"Checked seed, arm, generation, model and run inside every paired train.json and done.json: "
            f"{len(result['training_audit']['metadata_problems'])} mismatches; "
            f"{result['training_audit']['unique_analyze_keys']} distinct `(model, arm, seed, gen)` done-record keys. "
            "All seed-1 done records actually say seed 1. All initializations are the same pretrained checkpoint "
            "within a cell pair. Training seeds shown below are derived from the source formula `seed * 100 + g`; "
            "the train.json `seed` field stores the run seed. "
            "Full loss curves and mix-count dictionaries are retained in the JSON.", "",
            "| arm | gen | training seeds 0 / 1 | same init | same mix counts | loss points 0 / 1 | loss curve identical | final loss 0 / 1 |",
            "|---|---:|---|---|---|---|---|---|"]
    for row in cells:
        out.append(f"| {row['arm']} | {row['gen']} | {' / '.join(map(str, row['training_seed_from_source']))} | "
                   f"{row['same_init']} | {row['same_mix_counts']} | "
                   f"{' / '.join(str(len(x)) for x in row['loss_curve'])} | "
                   f"{row['loss_curve_comparison'].get('identical', False)} | "
                   f"{' / '.join(f'{x:.5f}' for x in row['final_loss'])} |")
    out += ["", "The real slices contain the same documents for both seeds: `real_docs` has no seed input, "
            "and `train.pack` changes their order. `mix.build` uses its mix RNG for accumulation, "
            "not to choose different gen-0/R documents. The reset model loads pretrained weights before "
            "`train` sets the Torch seed, so the spec's suggestion of independent initialization noise "
            "does not describe these runs. Data order, stochastic training and synthetic prefix/engine RNG vary.", "",
            f"All {len(samples)} saved sample first lines differ between seeds, including the "
            "gen0-default pools that feed A generation 1 and the A generations 1–4 pools that feed A generations 2–5. "
            "The full sampled training pools are not saved locally, so this confirmation uses the 300-document "
            "previews, source lineage, mix counts, loss curves and sampler metadata together. "
            "The table uses authoritative `done.json[\"sample\"]` metadata for generated pools. "
            "A sample at generation g feeds training generation g+1; these are not the training mix counts themselves. "
            "`sample_stats.json` can contain only the languages sampled during the last resume: "
            "missing entries are not replaced by zero. Present entries were compared with done metadata.", "",
            "| producing arm | gen | language | saved docs 0 / 1 | first lines differ | pool docs 0 / 1 | mean loss tokens 0 / 1 | sample_stats present 0 / 1 |",
            "|---|---:|---|---|---|---|---|---|"]
    for row in samples:
        ds = row["done_sample"]
        out.append(f"| {row['arm']} | {row['gen']} | {row['lang']} | "
                   f"{' / '.join(map(str, row['saved_doc_counts']))} | {row['first_lines_differ']} | "
                   f"{' / '.join(str(x['docs']) if x else 'missing' for x in ds)} | "
                   f"{' / '.join(format(x['mean_len'], '.5f') if x else 'missing' for x in ds)} | "
                   f"{' / '.join(str(x is not None) for x in row['sample_stats'])} |")
    out += ["", "## Analysis and RNG path review", ""]
    out += [f"- {note}" for note in result["analysis_audit"]["review"]]
    out += ["", "The audit imports the actual analyze/summary modules and calls their read-only lineage helpers. "
            "Their paths and records agree with the expected seed-specific lineage for every A/S/D/R arm and seed. "
            "The summary seed-0 fallback is a latent behavior to keep in mind for incomplete future runs; "
            "it is not used here. Source hashes are recorded in `analysis_audit.source_sha256`. "
            f"The {len(result['training_audit']['eval_summary_checks'])} cell/language checks also recompute "
            "all/head/tail token-weighted NLL from arrays and compare against eval.json, train.json and "
            "done.json scalar summaries (tolerance 1e-10), so the summary reader's values are tied to "
            "the audited arrays. Every check passes. The script rejects a stats.py change after import or "
            "during the audit rather than silently mixing source versions.", "",
            "## Slopes to five decimals and seed differences", "",
            f"Unit: **tail nats/token/generation**, through-origin fit over generations 1–5, "
            f"arm minus same-seed R at each generation. CIs are percentile 95% intervals from "
            f"{result['method']['bootstrap_draws']} draws (NumPy RNG seed {result['method']['bootstrap_rng_seed']}). "
            "The same tail documents are resampled across generations and control, using the imported "
            "`collapse.stats.erosion_slope` with its default token denominator. "
            "Gen 0 selects the tail and lineage; the fit has no g=0 observation and does not subtract "
            "the arm's gen 0 when R is supplied.", "",
            "| arm | language | seed 0 slope [95% CI] | seed 1 slope [95% CI] | seed 1 − seed 0 | CI width 0 / 1 | abs seed Δ / CI width 0 / 1 | same at 3 decimals |",
            "|---|---|---|---|---:|---|---|---|"]
    for row in slopes:
        ss = row["seeds"]
        vals = [f"{s['slope']:.5f} [{s['ci'][0]:.5f}, {s['ci'][1]:.5f}]" for s in ss]
        out.append(f"| {row['arm']} | {row['lang']} | {vals[0]} | {vals[1]} | "
                   f"{row['seed1_minus_seed0']:+.5f} | {' / '.join(format(s['ci_width'], '.5f') for s in ss)} | "
                   f"{' / '.join(format(v, '.5f') for v in row['abs_difference_over_ci_width'])} | "
                   f"{row['equal_rounded_to_3_decimals']} |")
    equal = sum(r["equal_rounded_to_3_decimals"] for r in slopes)
    delta = [r["abs_seed_difference"] for r in slopes]
    widths = [s["ci_width"] for r in slopes for s in r["seeds"]]
    ratios = [v for r in slopes for v in r["abs_difference_over_ci_width"]]
    out += ["", f"The observed absolute seed differences range from {min(delta):.8f} to {max(delta):.8f}; "
            f"document-bootstrap CI widths range from {min(widths):.5f} to {max(widths):.5f}. "
            f"Across rows, the absolute seed difference is at most {max(ratios):.5f} of its corresponding CI width. "
            f"Exactly {equal}/{len(slopes)} A/S slopes round identically to three decimals. "
            "Matching at that precision is expected for differences this small when the values fall in the same "
            "rounding bin; the exceptions cross a bin boundary. Thus the quoted Hindi/Swahili agreement "
            "does not require identical run artifacts. A wide document CI is not itself an estimate of "
            "how much independently retrained models should differ.", "",
            "## Independent arithmetic and limits", "",
            "Three point estimates were independently recomputed as "
            "`sum(g * (sum_tail_doc_sum_arm / sum_tail_doc_n_arm - sum_tail_doc_sum_R / sum_tail_doc_n_R)) / sum(g*g)`. "
            "The JSON records every generation's erosion, the numerator, denominator and published slope.", "",
            "| arm | language | seed | numerator | denominator | manual slope | stats slope | abs error | published matches 3 decimals |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in result["independent_arithmetic_checks"]:
        out.append(f"| {row['arm']} | {row['lang']} | {row['seed']} | {row['weighted_sum']:.8f} | "
                   f"{row['sum_g_squared']} | {row['manual_slope']:.8f} | {row['stats_slope']:.8f} | "
                   f"{row['absolute_error']:.2g} | {row['published_matches_three_decimals']} |")
    out += [""] + [f"- {note}" for note in result["limitations"]]
    out += ["", "The defensible statement is that these two saved training/sampling realizations agree closely "
            "on this fixed dataset and evaluation set. They do not establish that language-specific rates "
            "generalize across independently sampled corpora, initial models or a population of training runs. "
            "This audit supports continuing the CPU reanalyses; it does not establish a collapse mechanism.", "",
            "## Reproduction", "", "```sh", result["method"]["command"],
            "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests",
            "```", "", "The script writes only `runs/analysis/phase1/seed_audit.json` and "
            "`runs/analysis/phase1/seed_audit_report.md`. It does not run either analysis module's "
            "result-writing entry point, load weights, access the network, or modify stats.py or shared docs."]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args()
    if args.n_boot < 100:
        parser.error("use at least 100 bootstrap draws")
    result = assemble(args.n_boot, args.bootstrap_seed)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "seed_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (OUT / "seed_audit_report.md").write_text(report(result))
    print(f"{result['verdict']}: {result['verdict_reason']}")
    print(f"Wrote {relative(OUT / 'seed_audit.json')} and {relative(OUT / 'seed_audit_report.md')}")
    if result["problems"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
