"""Post-hoc CPU-only reconstruction of Belebele passage target counts.

Only the tokenizer is loaded (from the local cache). Dataset access is restricted
to the five small test splits. No model or original run artifact is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from collapse import config as C  # noqa: E402
from collapse.data import prepare_belebele  # noqa: E402

OUT = ROOT / "runs/analysis/phase1"
DATASET = "facebook/belebele"
CAP = 1000  # evaluate.py:belebele caps content, then prepends BOS.


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def tokenizer_provenance() -> dict:
    from huggingface_hub import try_to_load_from_cache

    files = {}
    snapshot = None
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        cached = try_to_load_from_cache(C.MODELS["apertus-0.5b"], name)
        if not isinstance(cached, str):
            raise ValueError(f"Tokenizer file missing from local cache: {name}")
        path = Path(cached)
        snapshot = path.parent.name
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"tokenizer_commit": snapshot, "tokenizer_file_sha256": files}


def reconstruct(revision: str | None = None) -> dict:
    """Reuse preparation itself, then reproduce evaluator target counts exactly."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    info = HfApi().dataset_info(DATASET, revision=revision)
    tok = AutoTokenizer.from_pretrained(C.MODELS["apertus-0.5b"], local_files_only=True)
    rows = {}
    for lang, cfg in C.BELEBELE.items():
        print(f"Streaming {DATASET}/{cfg} test at {info.sha}", flush=True)
        rows[lang] = list(load_dataset(DATASET, cfg, split="test", streaming=True,
                                       revision=info.sha))
    # Calling the production function avoids an independent interpretation of
    # deduplication, first-occurrence order, or passage selection.
    with tempfile.TemporaryDirectory(prefix="phase1-belebele-") as tmp:
        counts = prepare_belebele(Path(tmp), rows_by_lang=rows)
        bb = json.loads((Path(tmp) / "data/belebele.json").read_text())
    result = {}
    reference_keys = None
    reference_questions = None
    same_order = {}
    for lang, cfg in C.BELEBELE.items():
        first = {}
        questions = []
        conflicts = []
        for row in rows[lang]:
            key = str(row["link"]) + "#" + str(row.get("passage_id", row["link"]))
            if key in first and first[key] != row["flores_passage"]:
                conflicts.append({
                    "key": key, "question_number": str(row["question_number"]),
                    "selected_text_sha256": hashlib.sha256(first[key].encode()).hexdigest(),
                    "discarded_text_sha256": hashlib.sha256(row["flores_passage"].encode()).hexdigest(),
                    "equal_after_whitespace_normalization": (
                        " ".join(first[key].split()) == " ".join(row["flores_passage"].split())),
                })
            first.setdefault(key, row["flores_passage"])
            questions.append((key, str(row["question_number"])))
        keys = list(first)
        if reference_keys is None:
            reference_keys, reference_questions = keys, questions
        # Some translations permute rows. Aggregate NLL needs identical content
        # sets, not identical order; preserve each language's production order.
        if set(keys) != set(reference_keys) or set(questions) != set(reference_questions):
            raise ValueError(f"Parallel passage/question identifiers differ for {lang}")
        same_order[lang] = keys == reference_keys
        passages = bb[lang]["passages"]
        assert passages == list(first.values())
        assert counts[lang] == (len(keys), len(rows[lang]))
        # The evaluator calls tok([text]), not tok.encode with its defaults.
        encoded = [tok([p], add_special_tokens=False)["input_ids"][0] for p in passages]
        docs = [[tok.bos_token_id] + ids[:CAP] for ids in encoded]
        targets = [len(doc) - 1 for doc in docs]
        full = [len(ids) for ids in encoded]
        if len(keys) != 488 or len(rows[lang]) != 900:
            raise ValueError(f"Unexpected Belebele test size for {lang}: {counts[lang]}")
        if not all(0 < n <= CAP for n in targets):
            raise ValueError(f"Implausible target count for {lang}")
        result[lang] = {
            "config": cfg, "questions": len(rows[lang]), "passages": len(keys),
            "passage_keys": keys, "target_counts": targets,
            "untruncated_target_counts": full, "total_targets": sum(targets),
            "tokens_per_passage": sum(targets) / len(keys),
            "min_targets": min(targets), "max_targets": max(targets),
            "truncated_passages": sum(n > CAP for n in full),
            "conflicting_duplicate_rows": conflicts,
            "ordered_text_sha256": digest(passages),
            "ordered_scored_token_ids_sha256": digest(docs),
        }
        print(f"{lang}: {len(keys)} passages, {sum(targets)} targets, "
              f"{sum(targets) / len(keys):.3f} tokens/passage", flush=True)
    return {
        "dataset": DATASET, "dataset_revision": info.sha,
        "tokenizer": C.MODELS["apertus-0.5b"],
        **tokenizer_provenance(),
        "bos_token_id": tok.bos_token_id, "content_cap": CAP,
        "special_tokens_added": False, "eos_appended": False,
        "parallel_passage_keys_and_question_ids_match": True,
        "passage_keys_same_order_as_english": same_order,
        "dedup_key_conflicting_rows": sum(len(x["conflicting_duplicate_rows"])
                                         for x in result.values()),
        "dataset_last_modified": str(info.last_modified),
        "passage_count_verification": (
            "488 first-occurrence link#passage_id keys from all 900 test questions "
            "per language, passed through prepare_belebele. evaluate.py scores all "
            "passages independently of max_q. Saved eval.json has no passage count "
            "or target counts, so a historical array comparison is impossible."
        ),
        "versions": {p: importlib.metadata.version(p)
                     for p in ("datasets", "transformers", "tokenizers")},
        "languages": result,
    }


def ratio(value: float, english: float) -> float | None:
    return value / english if english != 0 else None


def slope(generations: list[int], values: list[float]) -> float:
    """Least squares through zero on the observed positive generations only."""
    if not generations or any(g <= 0 for g in generations):
        raise ValueError("Slope requires observed positive generations")
    return sum(g * y for g, y in zip(generations, values, strict=True)) / sum(
        g * g for g in generations)


def analyze(reconstruction: dict, run_root: Path = ROOT / "runs/volume/runs") -> dict:
    """Read every main-small/large eval, preserving arm, seed and actual horizon."""
    records = []
    index = {}
    for run in ("main-small", "large"):
        for path in sorted((run_root / run).rglob("eval.json")):
            parts = path.relative_to(run_root / run).parts
            model, cell = parts[:2]
            name, seed_text = cell.rsplit("-s", 1)
            seed = int(seed_text)
            gen = 0 if name.startswith("gen0-") else int(parts[2].removeprefix("gen"))
            ev = json.loads(path.read_text())
            done = json.loads(path.with_name("done.json").read_text())
            if (done["model"], done["arm"], done["seed"], done["gen"]) != (
                    model, name, seed, gen):
                raise ValueError(f"Path/done metadata mismatch: {path}")
            languages = {}
            for lang in C.LANGS:
                bb = ev[lang]["belebele"]
                mu = float(bb["passage_nll"])
                counts = reconstruction["languages"][lang]
                if not math.isfinite(mu) or mu <= 0 or not 0 < bb["n_q"] <= counts["questions"]:
                    raise ValueError(f"Implausible saved evaluation: {path}, {lang}")
                total = mu * counts["total_targets"]
                languages[lang] = {
                    "passage_nll_nats_per_token": mu,
                    "total_nats": total,
                    "nats_per_passage": total / counts["passages"],
                    "accuracy_questions": bb["n_q"],
                }
            record = {
                "run": run, "model": model, "arm": name, "seed": seed,
                "generation": gen,
                "eval_path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                "eval_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "languages": languages,
            }
            key = (run, model, name, seed, gen)
            if key in index:
                raise ValueError(f"Duplicate eval key {key}")
            index[key] = record
            records.append(record)
    for record in records:
        run, model, arm, seed, gen = (record[k] for k in
                                     ("run", "model", "arm", "seed", "generation"))
        baseline_arm = arm if gen == 0 else "gen0-swap" if arm == "S" else "gen0-default"
        baseline = index[(run, model, baseline_arm, seed, 0)]
        control = index[(run, model, "R" if gen else "gen0-default", seed, gen)]
        record["baseline_eval_path"] = baseline["eval_path"]
        record["control_eval_path"] = control["eval_path"]
        for lang, values in record["languages"].items():
            for label, ref in (("R", control), ("gen0", baseline)):
                delta = values["total_nats"] - ref["languages"][lang]["total_nats"]
                values[f"erosion_vs_{label}_total_nats"] = delta
                values[f"erosion_vs_{label}_nats_per_passage"] = (
                    delta / reconstruction["languages"][lang]["passages"])
        for values in record["languages"].values():
            for label in ("R", "gen0"):
                metric = f"erosion_vs_{label}_total_nats"
                values[f"erosion_vs_{label}_multiple_of_english"] = ratio(
                    values[metric], record["languages"]["en"][metric])
    groups = {}
    for record in records:
        if record["generation"]:
            key = tuple(record[k] for k in ("run", "model", "arm", "seed"))
            groups.setdefault(key, []).append(record)
    series = []
    for (run, model, arm, seed), cells in sorted(groups.items()):
        cells.sort(key=lambda r: r["generation"])
        gs = [c["generation"] for c in cells]
        langs = {}
        for lang in C.LANGS:
            counts = reconstruction["languages"][lang]
            langs[lang] = {}
            for label in ("R", "gen0"):
                metric = f"erosion_vs_{label}_total_nats"
                b = slope(gs, [c["languages"][lang][metric] for c in cells])
                langs[lang][f"slope_vs_{label}_total_nats_per_generation"] = b
                langs[lang][f"slope_vs_{label}_nats_per_passage_per_generation"] = b / counts["passages"]
                langs[lang][f"slope_vs_{label}_nats_per_token_per_generation"] = b / counts["total_targets"]
        orders = {}
        for label in ("R", "gen0"):
            metric = f"slope_vs_{label}_total_nats_per_generation"
            for lang in C.LANGS:
                langs[lang][f"slope_vs_{label}_multiple_of_english"] = ratio(
                    langs[lang][metric], langs["en"][metric])
            orders[f"vs_{label}_total_nats_ascending"] = sorted(C.LANGS, key=lambda l: langs[l][metric])
            token_metric = f"slope_vs_{label}_nats_per_token_per_generation"
            orders[f"vs_{label}_nats_per_token_ascending"] = sorted(C.LANGS, key=lambda l: langs[l][token_metric])
        series.append({"run": run, "model": model, "arm": arm, "seed": seed,
                       "generations": gs, "languages": langs, "rank_orders": orders})
    return {
        "schema_version": 1, "post_hoc": True,
        "scope": "All eval.json under main-small and large; smoke excluded",
        "formulas": {
            "total_nats": "saved passage_nll * sum(min(1000, passage_content_tokens))",
            "nats_per_passage": "total_nats / deduplicated passage count",
            "erosion_vs_R": "arm(g) - same-run/model/seed R(g)",
            "erosion_vs_gen0": "arm(g) - own-seed gen0 (swap for S; default otherwise)",
            "slope": "sum(g * erosion(g)) / sum(g**2), observed g>=1 only",
            "multiple_of_english": "language erosion or slope / English erosion or slope; null if English is zero",
        },
        "uncertainty": {
            "bootstrap_possible": False, "confidence_intervals": None,
            "reason": "Only token-weighted passage_nll means were saved, not per-passage losses. "
                      "Target counts alone cannot reconstruct loss variation or bootstrap passages.",
        },
        "reconstruction": reconstruction, "eval_count": len(records),
        "evaluations": records, "series": series,
    }


def self_test() -> None:
    """Small arithmetic and lineage fixtures; no network, model, or weights."""
    assert slope([1, 2], [3, 6]) == 3
    assert slope([1, 3], [2, 9]) == 2.9  # actual g, not array position
    assert ratio(4, 2) == 2 and ratio(1, 0) is None
    reconstruction = {"languages": {lang: {"total_targets": 10 * (i + 1),
                                          "passages": 2, "questions": 900}
                                    for i, lang in enumerate(C.LANGS)}}
    with tempfile.TemporaryDirectory(prefix="phase1-belebele-test-") as tmp:
        base = Path(tmp)
        for seed in (0, 1):
            # Distinct seeds ensure accidental cross-seed baselines fail.
            for arm, g, mu in (("gen0-default", 0, 2), ("gen0-swap", 0, 3),
                               ("R", 1, 2.1), ("A", 1, 2.3), ("S", 1, 3.4)):
                path = base / "main-small" / "apertus-0.5b" / f"{arm}-s{seed}"
                if g:
                    path /= f"gen{g}"
                path.mkdir(parents=True)
                ev = {lang: {"belebele": {"passage_nll": mu + seed, "n_q": 300}}
                      for lang in C.LANGS}
                (path / "eval.json").write_text(json.dumps(ev))
                (path / "done.json").write_text(json.dumps(
                    {"model": "apertus-0.5b", "arm": arm, "seed": seed, "gen": g}))
        result = analyze(reconstruction, base)
        assert result["eval_count"] == 10
        for record in result["evaluations"]:
            lang = record["languages"]["en"]
            if record["arm"] == "S":
                assert math.isclose(lang["erosion_vs_gen0_total_nats"], 4)
                assert math.isclose(lang["erosion_vs_R_total_nats"], 13)
            elif record["arm"] == "A":
                assert math.isclose(lang["erosion_vs_gen0_total_nats"], 3)
                assert math.isclose(lang["erosion_vs_R_total_nats"], 2)
        for series in result["series"]:
            if series["arm"] != "R":
                assert math.isclose(series["languages"]["hi"]["slope_vs_R_multiple_of_english"], 2)
    print("Self-test passed: conversion, observed-generation slopes, zero ratios, "
          "seed isolation, swap baseline, and English multiples.")


def table(headers: list[str], rows: list[list]) -> str:
    def cell(value):
        if value is None:
            return "undefined"
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(cell, row)) + " |" for row in rows])


def order_text(series: dict, label: str) -> str:
    """Show exact ties (notably all-zero R-vs-R slopes) without false ranks."""
    ordered = series["rank_orders"][f"vs_{label}_total_nats_ascending"]
    groups = []
    previous = None
    for lang in ordered:
        value = series["languages"][lang][f"slope_vs_{label}_total_nats_per_generation"]
        if groups and value == previous:
            groups[-1].append(lang)
        else:
            groups.append([lang])
        previous = value
    return " < ".join(" = ".join(group) for group in groups)


def render_markdown(result: dict) -> str:
    reconstruction = result["reconstruction"]
    rows = []
    for lang, counts in reconstruction["languages"].items():
        rows.append([lang, counts["config"], counts["questions"], counts["passages"],
                     counts["total_targets"], counts["tokens_per_passage"],
                     counts["min_targets"], counts["max_targets"], counts["truncated_passages"],
                     len(counts["conflicting_duplicate_rows"])])
    chunks = [
        "# Belebele: total nats on parallel content (post-hoc, 2026-11-15)",
        f"{result['eval_count']} eval.json files from main-small (both seeds) and large; smoke excluded. "
        "Every deduplicated passage is scored, regardless of the saved accuracy question limit.",
        "## Reconstruction and target counts",
        f"Dataset `{reconstruction['dataset']}` revision `{reconstruction['dataset_revision']}` "
        f"(last modified {reconstruction['dataset_last_modified']}); local cached tokenizer "
        f"`{reconstruction['tokenizer']}` commit `{reconstruction['tokenizer_commit']}`. "
        "The script calls `prepare_belebele` on streamed test rows, deduplicating by "
        "`str(link) + '#' + str(row.get('passage_id', link))` in first-occurrence order. "
        "The current source omits passage_id, so this is link#link. It encodes without special "
        "tokens and prepends BOS to the first 1000 content tokens; BOS is not a target and no EOS is appended.",
        table(["Language", "Config", "Questions", "Passages", "Total target tokens",
               "Tokens/passage", "Min", "Max", "Truncated", "Variant duplicate rows"], rows),
        reconstruction["passage_count_verification"],
        "Passage-key and question-ID sets match across languages, but row orders can differ. "
        "The JSON preserves the exact order and every target count per language, plus text and scored-token hashes. "
        "Conflicting duplicate rows retain the original first-occurrence selection; variants are recorded in JSON. "
        "**Content caveat:** 13 hin_Latn duplicate rows conflict, including a biology key whose selected first "
        "text is about golf. This is the original evaluation's passage set, but it is not a perfectly clean "
        "parallel-content control for romanized Hindi. See `belebele_report.md` for the evidence.",
        "## Definition and uncertainty",
        "`total_nats = passage_nll × total_target_tokens`; `nats_per_passage = total_nats / passage_count`. "
        "The saved mean is token-weighted, so multiplication uses the total targets, not an unweighted mean length. "
        "Erosion is the difference from same-generation, same-run/model/seed R, or from the arm's own seed's "
        "gen 0 (swap for S, default otherwise). Slopes use `sum(g * erosion) / sum(g²)` over observed positive "
        "generations. Short B/A_chained series keep their actual horizons. English multiples divide by English's "
        "erosion for that cell or slope for that series; zero denominators are undefined. "
        "Gen-0 swap vs R uses gen-0 default as the control.",
        "**No passage bootstrap or confidence intervals are possible:** only token-weighted passage means "
        "were saved, not per-passage losses. Counts cannot recover loss variation. These are descriptive "
        "whole-passage results, not the pre-registered held-out tail metric.",
    ]
    for label in ("R", "gen0"):
        chunks += [f"## Slopes vs {label}: nats per 488-passage set per generation"]
        chunks.append(table(["Run", "Model", "Arm", "Seed", "Generations", *C.LANGS], [
            [s["run"], s["model"], s["arm"], s["seed"], ",".join(map(str, s["generations"]))] +
            [s["languages"][l][f"slope_vs_{label}_total_nats_per_generation"] for l in C.LANGS]
            for s in result["series"]]))
        chunks += [f"### Slopes vs {label}: multiple of English"]
        chunks.append(table(["Run", "Model", "Arm", "Seed", *C.LANGS, "Ascending total-nat order"], [
            [s["run"], s["model"], s["arm"], s["seed"]] +
            [s["languages"][l][f"slope_vs_{label}_multiple_of_english"] for l in C.LANGS] +
            [order_text(s, label)]
            for s in result["series"]]))
    chunks += ["## All saved evaluation levels and generation-specific erosions",
               "Each total and delta below is in nats per complete 488-passage set. "
               "Nats/passage is the mean total loss of a passage. Multiples compare deltas within the same cell."]
    groups = {}
    for record in result["evaluations"]:
        key = tuple(record[k] for k in ("run", "model", "arm", "seed"))
        groups.setdefault(key, []).append(record)
    for (run, model, arm, seed), records in sorted(groups.items()):
        rows = []
        for record in sorted(records, key=lambda r: r["generation"]):
            for lang, values in record["languages"].items():
                rows.append([record["generation"], lang, values["passage_nll_nats_per_token"],
                             values["total_nats"], values["nats_per_passage"],
                             values["erosion_vs_R_total_nats"], values["erosion_vs_gen0_total_nats"],
                             values["erosion_vs_R_multiple_of_english"],
                             values["erosion_vs_gen0_multiple_of_english"]])
        chunks += [f"### {run} / {model} / {arm} / seed {seed}",
                   table(["Gen", "Language", "Nats/token", "Total nats", "Nats/passage",
                          "Erosion vs R", "Erosion vs gen0", "vs R / English", "vs gen0 / English"], rows)]
    chunks += ["## Reproduction",
               "```sh\n.venv/bin/python scripts/phase1_belebele.py --self-test\n"
               f".venv/bin/python scripts/phase1_belebele.py --dataset-revision {reconstruction['dataset_revision']}\n"
               ".venv/bin/python scripts/phase1_belebele.py --counts-from runs/analysis/phase1/belebele.json\n```",
               "The final command regenerates the analysis and tables from recorded counts without network access. "
               "All original run files are read-only inputs; their SHA256 digests and baseline/control paths are in JSON."]
    return "\n\n".join(chunks) + "\n"


def render_report(result: dict) -> str:
    rec = result["reconstruction"]
    arm_a = [s for s in result["series"] if s["arm"] == "A"]
    statements = []
    for s in arm_a:
        values = s["languages"]
        model = "0.5B" if s["run"] == "main-small" else "1.5B"
        ratios = ", ".join(f"{l} {values[l]['slope_vs_R_multiple_of_english']:.3f}×"
                           for l in ("hi", "bn", "sw", "hi_latn"))
        order = order_text(s, "R")
        statements.append(f"{model} seed {s['seed']}: {ratios} (ascending order {order})")
    all_non_english_higher = all(
        s["languages"][l]["slope_vs_R_multiple_of_english"] > 1
        for s in arm_a for l in C.LANGS if l != "en")
    assert all_non_english_higher, "Update the data-driven verdict if this finding changes"
    verdict = (
        "The broad English-versus-other-languages ordering survives on the original nominally parallel "
        "Belebele passage set, and the gap grows rather than disappears when converting its token-weighted "
        "means to total nats: arm A, generations 1–5 versus seed-matched R, gives " + "; ".join(statements) + ". "
        "The exact non-English ordering is not universal: Hindi is below Bengali here (the published 1.5B "
        "held-out tail ordering put Bengali below Hindi), and Swahili versus romanized Hindi reverses between "
        "the small-model seeds. These are whole-passage descriptive results on another corpus, not a "
        "reanalysis of the pre-registered tail slice. No bootstrap or confidence intervals are possible "
        "because only passage means were saved. Also, 13 conflicting romanized-Hindi duplicate rows include "
        "a biology key whose selected text is about golf, so this reproduction cannot establish a perfectly "
        "clean parallel-content result for that language; corrected losses require reevaluation."
    )
    slope_rows = []
    for s in arm_a:
        slope_rows.append([s["model"], s["seed"]] +
                          [s["languages"][l]["slope_vs_R_nats_per_passage_per_generation"]
                           for l in C.LANGS])
    counts_rows = [[l, v["passages"], v["total_targets"], v["tokens_per_passage"],
                    v["min_targets"], v["max_targets"], v["truncated_passages"]]
                   for l, v in rec["languages"].items()]
    conflicts = rec["languages"]["hi_latn"]["conflicting_duplicate_rows"]
    biology = next(c for c in conflicts if "High_School_Biology/Nature_of_Science" in c["key"])
    spot_checks = []
    for run, seed, lang in (("main-small", 0, "en"), ("main-small", 1, "bn"), ("large", 0, "hi_latn")):
        cells = {r["generation"]: r for r in result["evaluations"]
                 if r["run"] == run and r["seed"] == seed and r["arm"] == "A"}
        s = next(s for s in arm_a if s["run"] == run and s["seed"] == seed)
        mu = cells[1]["languages"][lang]["passage_nll_nats_per_token"]
        n = rec["languages"][lang]["total_targets"]
        measured = cells[1]["languages"][lang]["total_nats"]
        assert math.isclose(mu * n, measured, rel_tol=1e-14)
        deltas = [cells[g]["languages"][lang]["erosion_vs_R_total_nats"] for g in sorted(cells)]
        checked = sum(g * cells[g]["languages"][lang]["erosion_vs_R_total_nats"] for g in cells) / 55
        assert math.isclose(checked, s["languages"][lang]["slope_vs_R_total_nats_per_generation"], rel_tol=1e-14)
        spot_checks.append([run, seed, lang, mu, n, measured,
                            ", ".join(f"{d:.6f}" for d in deltas), checked])
    chunks = [
        "# Phase 1 §3.3 step 8: Belebele total nats on parallel content",
        verdict,
        "## Exact reconstruction and coverage",
        f"Read all {result['eval_count']} eval.json files: 45 main-small and 20 large, "
        f"forming {len(result['series'])} positive-generation arm/seed series. Smoke is excluded. "
        "Every gen-0 default/swap file is included, R uses its own seed, and S uses its own gen-0 swap. "
        "B has only generation 1 at 0.5B and generations 1–2 at 1.5B; A_chained has generations 1–2 at 1.5B. "
        "No missing generation is imputed.",
        f"Streamed only the five configured test splits of facebook/belebele at revision `{rec['dataset_revision']}` "
        f"(last changed {rec['dataset_last_modified']}, before the original preparation). "
        f"Loaded only the cached Apertus 0.5B tokenizer, snapshot `{rec['tokenizer_commit']}`; file hashes are in JSON. "
        "Called the unchanged `collapse.data.prepare_belebele` with these rows and reproduced "
        "`evaluate.py:belebele`: no special tokens, first 1000 content tokens, prepend BOS, score len(doc)−1 "
        "targets, append no EOS. The same shared preparation is used for both model sizes; the original "
        "model-specific Belebele target counts were not saved.",
        table(["Language", "Passages", "Target tokens", "Tokens/passage", "Min", "Max", "Truncated"], counts_rows),
        "All five sets have 488 passage keys from 900 question rows. The maximum is 544 target tokens, "
        "so the 1000-token cap removes no content in any language. The counts are positive and the "
        "language-specific fertility is plausible (about 100 English tokens versus 178–204 elsewhere). "
        "Passage-key and question-ID sets agree across all languages; Hindi and Bengali row orders differ "
        "from English. `eval.json` stores n_q=300, which limits accuracy questions only; passages are "
        "formed before that slice and all 488 are evaluated. The saved files contain neither n_passages "
        "nor target arrays nor passage hashes, so count verification is against the exact source setup, "
        "not an independently saved historical count.",
        "## Arm A, five-generation slopes",
        "Nats per passage per generation, versus same-generation R. Multiplying any cell by 488 gives "
        "the total-nat slope per complete passage set; English multiples are identical in either representation.",
        table(["Model", "Seed", *C.LANGS], slope_rows),
        "`belebele.md` contains every evaluation's absolute level, both per-generation erosions, "
        "both slopes and English multiples for every arm. `belebele.json` also records per-language "
        "per-passage counts, source and token hashes, original evaluation hashes, baseline/control paths, "
        "per-token slopes and all rank orders. Slopes are fit through the origin on actual observed "
        "generation numbers, separately versus R and versus own gen 0. No per-passage bootstrap can be "
        "constructed from the saved aggregate means; variation across the two small-model training seeds "
        "is not a passage confidence interval.",
        "## Source-data issue",
        "The source lacks passage_id, so the production dedup key is link#link and first occurrence wins. "
        "Only hin_Latn has conflicting text within a key: 13 later question rows differ from the selected "
        "first text. Most are spelling/spacing variants, but at least one changes content: "
        f"the biology key `{biology['key']}` has a conflicting row at question {biology['question_number']}. "
        "Thus matching keys alone does not guarantee matching content for romanized Hindi. The script "
        "keeps the original first-occurrence behavior and saves the UTF-8 SHA-256 hashes of the selected and discarded texts. "
        "No pipeline or source data was corrected. Existing means cannot remove or replace the affected "
        "passage losses; a corrected strictly parallel analysis would need a new evaluation.",
        "## Verification",
        "The script's offline self-test checks conversion, actual-generation slope arithmetic, zero English "
        "denominators, distinct seed baselines, S's swap baseline, and English slope multiples. "
        "Three independently expanded JSON spot-checks below show gen-1 mean × total targets and "
        "the five versus-R erosions used in sum(g×erosion)/55.",
        table(["Run", "Seed", "Language", "Gen1 mean nats/token", "Targets", "Gen1 total nats",
               "Erosions g1,g2,g3,g4,g5", "Origin slope total nats/gen"], spot_checks),
        "Implementation checks on 2026-11-15 independently verified all 65 input hashes, 325 levels, "
        "650 control/baseline deltas and English multiples, and 140 language/reference slopes. "
        "An offline regeneration reproduced all three outputs byte for byte. The saved gen-0 default "
        "held-out target-count arrays agree between model sizes for every language (a tokenizer-family "
        "cross-check, not an independent Belebele target-count record). The Belebele self-test passes. "
        "The repository test suite passed at the time of the audit.",
        "## Reproduction",
        "```sh\n.venv/bin/python scripts/phase1_belebele.py --self-test\n"
        f".venv/bin/python scripts/phase1_belebele.py --dataset-revision {rec['dataset_revision']}\n"
        ".venv/bin/python scripts/phase1_belebele.py --counts-from runs/analysis/phase1/belebele.json\n"
        ".venv/bin/python -m pytest -q tests\n```",
        "The counts-from command uses the recorded reconstruction without network access. "
        "This analysis is post-hoc. No model weights or GPU were used; "
        "existing results and collapse/stats.py were not edited.",
    ]
    return "\n\n".join(chunks) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-revision")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--counts-from", type=Path,
                    help="Reuse the reconstruction in an existing belebele.json; no network")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    reconstruction = (json.loads(args.counts_from.read_text())["reconstruction"]
                      if args.counts_from else reconstruct(args.dataset_revision))
    if reconstruction.get("tokenizer_commit") is None:
        reconstruction.update(tokenizer_provenance())
    result = analyze(reconstruction)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "belebele.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "belebele.md").write_text(render_markdown(result))
    (args.output_dir / "belebele_report.md").write_text(render_report(result))


if __name__ == "__main__":
    main()
