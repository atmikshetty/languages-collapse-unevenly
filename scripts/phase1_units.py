"""CPU-only, post-hoc unit audit of saved per-document NLLs.

Token/relative views now:
    .venv/bin/python scripts/phase1_units.py --token-only
All views, requiring verified per-document heldout counts:
    .venv/bin/python scripts/phase1_units.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from collapse.config import LANGS  # noqa: E402
from collapse.stats import erosion_slope  # noqa: E402

SERIES = (("main-small", "apertus-0.5b"), ("large", "apertus-1.5b"))
SUBSETS = ("tail", "head", "all")
UNITS = {"nats/token": ("n_targets", 1.0), "bits/byte": ("n_bytes", 1 / np.log(2)),
         "bits/character": ("n_chars", 1 / np.log(2)),
         "bits/word": ("n_words", 1 / np.log(2)), "relative_pct": (None, 100.0)}
REQUIRED = ("n_targets", "n_bytes", "n_chars", "n_words", "ends_with_eos", "full_len")


def read_json(path):
    return json.loads(Path(path).read_text())


def load_series(volume: Path):
    """Load every available nonsmoke arm, including short B/chained lineages and R."""
    out = {}
    for run, model in SERIES:
        base = volume / run / model
        if not base.is_dir():
            raise FileNotFoundError(f"missing model results: {base}")
        for arm_dir in sorted(base.iterdir()):
            match = re.fullmatch(r"(.+)-s(\d+)", arm_dir.name)
            if not match or match[1].startswith("gen0-") or not arm_dir.is_dir():
                continue
            arm, seed = match[1], int(match[2])
            generations = sorted(int(p.parent.name[3:]) for p in arm_dir.glob("gen*/eval.json"))
            if not generations:
                continue
            if generations != list(range(1, max(generations) + 1)):
                raise ValueError(f"noncontiguous generation sequence: {arm_dir}")
            shares = "swap" if arm == "S" else "default"
            paths = [base / f"gen0-{shares}-s{seed}" / "eval.json"]
            paths += [arm_dir / f"gen{g}" / "eval.json" for g in generations]
            ctrl_paths = [base / f"gen0-default-s{seed}" / "eval.json"]
            ctrl_paths += [base / f"R-s{seed}" / f"gen{g}" / "eval.json" for g in generations]
            # No cross-seed or own-gen0 fallback: incomplete controls must be explicit failures.
            arm_evals = [read_json(p) for p in paths]
            ctrl_evals = [read_json(p) for p in ctrl_paths]
            out[f"{model}|{arm}|s{seed}"] = {
                "model": model, "arm": arm, "seed": seed, "arm_evals": arm_evals,
                "ctrl_evals": ctrl_evals, "paths": [str(p.relative_to(volume)) for p in paths],
                "control_paths": [str(p.relative_to(volume)) for p in ctrl_paths],
            }
    if not out:
        raise ValueError(f"no evaluation lineages found under {volume}")
    return out


def validate_evals(series):
    """Reject reordered or changed heldout sets across models, arms, generations and seeds."""
    references = {}
    for key, s in series.items():
        for ev in s["arm_evals"] + s["ctrl_evals"]:
            for lang in LANGS:
                v = ev[lang]
                n, tail, sums = (np.asarray(v[k]) for k in ("doc_n", "tail", "doc_sum"))
                if n.ndim != 1 or tail.shape != n.shape or sums.shape != n.shape:
                    raise ValueError(f"misaligned document arrays: {key}/{lang}")
                if not np.all(np.isfinite(sums)) or np.any(n <= 0):
                    raise ValueError(f"invalid document NLL/counts: {key}/{lang}")
                if tail.dtype != np.bool_ or not tail.any() or tail.all():
                    raise ValueError(f"invalid tail mask: {key}/{lang}")
                if lang not in references:
                    references[lang] = (n, tail)
                rn, rt = references[lang]
                if not np.array_equal(n, rn) or not np.array_equal(tail, rt):
                    raise ValueError(f"heldout doc_n/tail changed or reordered: {key}/{lang}")
    return references


def load_heldout(directory: Path, lang: str, expected_n: np.ndarray):
    candidates = [directory / f"{lang}.json", directory / f"{lang}.npz"]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        raise FileNotFoundError(f"missing per-document heldout counts: {candidates[0]} or {candidates[1]}; "
                                "use --token-only for explicitly partial results")
    # If both exist, require agreement rather than silently trusting a possibly stale file.
    loaded = []
    for path in existing:
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as source:
                data = {k: np.asarray(source[k]) for k in REQUIRED if k in source}
        else:
            source = read_json(path)
            data = {k: np.asarray(source[k]) for k in REQUIRED if k in source}
        missing = set(REQUIRED) - data.keys()
        if missing:
            raise ValueError(f"{path}: missing per-document arrays {sorted(missing)}")
        for name, values in data.items():
            if values.shape != expected_n.shape:
                raise ValueError(f"{path}: {name} shape {values.shape} != doc_n shape {expected_n.shape}")
            if name == "ends_with_eos":
                if not np.all(np.isin(values, [0, 1])):
                    raise ValueError(f"{path}: ends_with_eos must be boolean")
            elif not np.all(np.isfinite(values)) or np.any(values <= 0) or np.any(values != values.astype(np.int64)):
                raise ValueError(f"{path}: {name} must contain positive finite integer counts")
        if not np.array_equal(data["n_targets"], expected_n):
            bad = np.flatnonzero(data["n_targets"] != expected_n)
            raise ValueError(f"{path}: n_targets != doc_n at {len(bad)} documents; first indices {bad[:10].tolist()}")
        loaded.append(data)
    for other in loaded[1:]:
        if any(not np.array_equal(loaded[0][k], other[k]) for k in REQUIRED):
            raise ValueError(f"conflicting JSON and NPZ heldout arrays for {lang}")
    return loaded[0], [str(p) for p in existing]


def regression_check(series, results_path: Path, summary_path: Path):
    """Published A slopes, their CIs, and g5 erosion must round identically."""
    summary, results = summary_path.read_text(), results_path.read_text()
    rows = []
    for model, seed in (("apertus-1.5b", 0), ("apertus-0.5b", 0), ("apertus-0.5b", 1)):
        key = f"{model}|A|s{seed}"
        s = series[key]
        section = summary.split(f"## {model} arm A seed {seed}\n")[1].split("\n## ")[0]
        gen5 = re.search(r"^\| 5 \| (.*) \|$", section, re.M).group(1).split(" | ")
        published = re.findall(r"(en|hi|bn|sw|hi_latn) ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]", section)
        if len(published) != len(LANGS):
            raise ValueError(f"could not parse five published slopes for {key}")
        for i, (lang, slope, lo, hi) in enumerate(published):
            r = erosion_slope(s["arm_evals"], s["ctrl_evals"], lang, n_boot=1000)
            idx = np.flatnonzero(s["arm_evals"][0][lang]["tail"])
            ev, ctrl = s["arm_evals"][5][lang], s["ctrl_evals"][5][lang]
            erosion = float((np.asarray(ev["doc_sum"])[idx].sum() - np.asarray(ctrl["doc_sum"])[idx].sum())
                            / np.asarray(ev["doc_n"])[idx].sum())
            measured = [r["slope"], *r["ci"], erosion]
            expected = [slope, lo, hi, gen5[i]]
            if [f"{v:+.3f}" for v in measured] != expected:
                raise ValueError(f"published regression failed {key}/{lang}: {measured} vs {expected}")
            rows.append({"series": key, "language": lang, "slope": r["slope"], "ci": r["ci"],
                         "gen5_erosion": erosion, "summary_3dp": expected})
    # RESULTS.md's main table reports seed 0; its seed-1 prose is rounded separately.
    table_langs = ("en", "bn", "hi", "sw", "hi_latn")
    for label, model in (("1.5B", "apertus-1.5b"), ("0.5B", "apertus-0.5b")):
        for suffix, field in (("slope", "slope"), ("gen-5 erosion", "gen5_erosion")):
            cells = re.search(rf"^\| {label} {suffix} \| (.*) \|$", results, re.M).group(1).split(" | ")
            for lang, cell in zip(table_langs, cells, strict=True):
                row = next(r for r in rows if r["series"] == f"{model}|A|s0" and r["language"] == lang)
                if f"{row[field]:.3f}" != f"{float(cell.split()[0]):.3f}":
                    raise ValueError(f"RESULTS.md regression failed: {label}/{lang}/{field}")
    return {"status": "pass", "precision_decimals": 3, "summary_rows": rows,
            "results_main_table": "both model sizes, seed 0, all languages: slopes and g5 erosion match",
            "sources": [str(results_path), str(summary_path)]}


def subset_mask(tail, subset):
    return tail if subset == "tail" else ~tail if subset == "head" else np.ones_like(tail, dtype=bool)


def percentile_ci(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def fit_units(arm, control, counts, mask, *, n_boot, seed, units):
    """Ratio of summed NLL/counts, resampling documents together at every generation.

    Reuse draws across units and arms of one language/subset, but use independent
    RNG streams across languages. Chunk draws to keep memory small on the laptop.
    """
    a, c = arm[:, mask], control[:, mask]
    denoms = {u: np.asarray(counts[field], dtype=float)[mask]
              for u, (field, _) in UNITS.items() if u in units and field is not None}
    gs = np.arange(1, len(arm), dtype=float)

    def estimate(a_sum, c_sum, d_sums):
        values = {}
        for unit in units:
            field, scale = UNITS[unit]
            if field is None:
                ratio = a_sum / c_sum
                level = scale * ratio
                erosion = scale * (ratio - 1)
                ref = np.full_like(level, scale)
            else:
                level = scale * a_sum / d_sums[unit]
                ref = scale * c_sum / d_sums[unit]
                erosion = level - ref
            slope = (erosion[..., 1:] * gs).sum(axis=-1) / (gs * gs).sum()
            values[unit] = (level, ref, erosion, slope)
        return values

    point = estimate(a.sum(axis=1), c.sum(axis=1), {u: d.sum() for u, d in denoms.items()})
    boots = {u: [] for u in units}
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, 64):
        draw = rng.choice(a.shape[1], size=(min(64, n_boot - start), a.shape[1]), replace=True)
        # One generation at a time avoids a large (generations, draws, documents) allocation.
        a_sum = np.stack([row[draw].sum(axis=1) for row in a], axis=1)
        c_sum = np.stack([row[draw].sum(axis=1) for row in c], axis=1)
        d_sums = {u: d[draw].sum(axis=1)[:, None] for u, d in denoms.items()}
        for u, (_, _, _, slopes) in estimate(a_sum, c_sum, d_sums).items():
            boots[u].append(slopes)
    result = {}
    for u, (level, ref, erosion, slope) in point.items():
        b = np.concatenate(boots[u])
        result[u] = {"gen0_level": float(level[0]), "levels": level.tolist(), "control_levels": ref.tolist(),
                     "erosion": erosion.tolist(), "slope": float(slope), "ci": percentile_ci(b), "boots": b}
    return result


def ratio_summary(numerator, denominator):
    """Percentile ratio CI; caller provides independent cross-language draws.

    Flag unstable ratios if the denominator CI crosses zero. Identically zero R
    slopes are undefined and are serialized as null rather than NaN/Infinity.
    """
    if denominator["slope"] == 0 or np.any(denominator["boots"] == 0):
        return {"ratio": None, "ci": None, "denominator_ci_crosses_zero": True}
    draws = numerator["boots"] / denominator["boots"]
    return {"ratio": numerator["slope"] / denominator["slope"], "ci": percentile_ci(draws),
            "denominator_ci_crosses_zero": denominator["ci"][0] <= 0 <= denominator["ci"][1]}


def compute_analysis(series, heldout, *, n_boot=1000, bootstrap_seed=20261115):
    units = list(UNITS) if heldout else ["nats/token", "relative_pct"]
    out, internal = {}, {}
    for key, s in series.items():
        record = {k: s[k] for k in ("model", "arm", "seed", "paths", "control_paths")}
        record["generations"] = list(range(len(s["arm_evals"])))
        record["subsets"] = {}
        internal[key] = {}
        for si, subset in enumerate(SUBSETS):
            langs = {}
            for li, lang in enumerate(LANGS):
                a = np.asarray([e[lang]["doc_sum"] for e in s["arm_evals"]], dtype=float)
                c = np.asarray([e[lang]["doc_sum"] for e in s["ctrl_evals"]], dtype=float)
                tail = np.asarray(s["arm_evals"][0][lang]["tail"], dtype=bool)
                mask = subset_mask(tail, subset)
                counts = heldout.get(lang, {"n_targets": np.asarray(s["arm_evals"][0][lang]["doc_n"])})
                langs[lang] = fit_units(a, c, counts, mask, n_boot=n_boot,
                                       seed=np.random.SeedSequence([bootstrap_seed, li, si]), units=units)
            internal[key][subset] = langs
            unit_rows = {}
            for unit in units:
                rows = {}
                for lang in LANGS:
                    r = langs[lang][unit]
                    row = {k: v for k, v in r.items() if k != "boots"}
                    row["multiple_of_english"] = (ratio_summary(r, langs["en"][unit]) if lang != "en"
                                                    else {"ratio": 1.0, "ci": [1.0, 1.0],
                                                          "denominator_ci_crosses_zero": False}
                                                    if r["slope"] else {"ratio": None, "ci": None,
                                                                         "denominator_ci_crosses_zero": True})
                    rows[lang] = row
                unit_rows[unit] = {"languages": rows,
                                   "rank_descending": sorted(LANGS, key=lambda l: -rows[l]["slope"])}
            record["subsets"][subset] = unit_rows
        out[key] = record
    return out, internal, units


def heldout_summary(references, heldout):
    out = {}
    for lang, (n, tail) in references.items():
        out[lang] = {}
        for subset in SUBSETS:
            mask = subset_mask(tail, subset)
            row = {"n_documents": int(mask.sum()), "n_targets": int(n[mask].sum())}
            if lang in heldout:
                counts = heldout[lang]
                for field, suffix in (("n_bytes", "byte"), ("n_chars", "character"), ("n_words", "word")):
                    row[field] = int(counts[field][mask].sum())
                    row[f"tokens_per_{suffix}"] = row["n_targets"] / row[field]
                row["ends_with_eos_fraction"] = float(np.asarray(counts["ends_with_eos"])[mask].mean())
            out[lang][subset] = row
    return out


def claim_checks(series, analysis, internal, heldout, *, n_boot, bootstrap_seed, units):
    claims = {"ordering": {}, "share_swap": {}, "accumulation": {}, "english_only_spill": {}}
    for key, s in series.items():
        if s["arm"] == "A":
            claims["ordering"][key] = {
                u: {"rank_descending": analysis[key]["subsets"]["tail"][u]["rank_descending"],
                    "multiple_of_english": {l: analysis[key]["subsets"]["tail"][u]["languages"][l]["multiple_of_english"]
                                            for l in LANGS}}
                for u in units}
        if s["arm"] == "D":
            claims["english_only_spill"][key] = {}
            for u in units:
                rows = {}
                for lang, row in analysis[key]["subsets"]["tail"][u]["languages"].items():
                    ratio = row["multiple_of_english"]
                    rows[lang] = {"slope": row["slope"], "ci": row["ci"], "percent_of_english_rate": {
                        "point": None if ratio["ratio"] is None else 100 * ratio["ratio"],
                        "ci": None if ratio["ci"] is None else [100 * v for v in ratio["ci"]]}}
                claims["english_only_spill"][key][u] = rows
        if s["arm"] == "S":
            akey = f"{s['model']}|A|s{s['seed']}"
            claims["share_swap"][key] = {}
            for u in units:
                rows = {}
                for lang in LANGS:
                    a, swap = internal[akey]["tail"][lang][u], internal[key]["tail"][lang][u]
                    ratio = ratio_summary(swap, a)
                    rows[lang] = {"A_slope": a["slope"], "S_slope": swap["slope"],
                                  "S_minus_A": swap["slope"] - a["slope"],
                                  "paired_difference_ci": percentile_ci(swap["boots"] - a["boots"]),
                                  "slope_change_pct": 100 * (ratio["ratio"] - 1),
                                  "slope_change_pct_ci": [100 * (v - 1) for v in ratio["ci"]],
                                  "S_gen0_erosion_vs_default_R": analysis[key]["subsets"]["tail"][u]["languages"][lang]["erosion"][0]}
                claims["share_swap"][key][u] = rows
        if s["arm"] == "B":
            akey = f"{s['model']}|A|s{s['seed']}"
            replace = series[akey]
            length = len(s["arm_evals"])
            claims["accumulation"][key] = {"matched_generations": list(range(1, length)), "units": {}}
            for li, lang in enumerate(LANGS):
                a = np.asarray([ev[lang]["doc_sum"] for ev in replace["arm_evals"][:length]])
                c = np.asarray([ev[lang]["doc_sum"] for ev in replace["ctrl_evals"][:length]])
                mask = np.asarray(replace["arm_evals"][0][lang]["tail"], dtype=bool)
                counts = heldout.get(lang, {"n_targets": np.asarray(replace["arm_evals"][0][lang]["doc_n"])})
                afit = fit_units(a, c, counts, mask, n_boot=n_boot,
                                 seed=np.random.SeedSequence([bootstrap_seed, li, 0]), units=units)
                for u in units:
                    b = internal[key]["tail"][lang][u]
                    ratio = ratio_summary(b, afit[u])
                    claims["accumulation"][key]["units"].setdefault(u, {})[lang] = {
                        "A_matched_slope": afit[u]["slope"], "B_slope": b["slope"],
                        "reduction_pct": 100 * (1 - ratio["ratio"]),
                        "paired_reduction_pct_ci": [100 * (1 - v) for v in ratio["ci"][::-1]],
                        "B_multiple_of_english": analysis[key]["subsets"]["tail"][u]["languages"][lang]["multiple_of_english"]}
    return claims


def markdown_table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + [
        "| " + " | ".join(str(v) for v in row) + " |" for row in rows]


def fmt_ci(value, ci, precision=4):
    if value is None:
        return "undefined"
    return f"{value:.{precision}f} [{ci[0]:.{precision}f}, {ci[1]:.{precision}f}]"


def verdict_paragraph(analysis, units):
    large = analysis["apertus-1.5b|A|s0"]["subsets"]["tail"]
    small = [analysis[f"apertus-0.5b|A|s{s}"]["subsets"]["tail"] for s in (0, 1)]

    def multiple(view, unit, lang):
        return view[unit]["languages"][lang]["multiple_of_english"]["ratio"]

    text = ("For arm A over generations 1–5 on tail documents, the 1.5B seed-0 ordering "
            + " > ".join(large["nats/token"]["rank_descending"]) + " "
            + ("survives" if large["nats/token"]["rank_descending"] == large["relative_pct"]["rank_descending"] else "changes")
            + " in relative erosion. Romanized Hindi/English and Swahili/English change from "
            + f"{multiple(large, 'nats/token', 'hi_latn'):.2f}× and {multiple(large, 'nats/token', 'sw'):.2f}× "
            + f"in nats/token to {multiple(large, 'relative_pct', 'hi_latn'):.2f}× and "
            + f"{multiple(large, 'relative_pct', 'sw'):.2f}× in relative erosion. ")
    for unit in ("nats/token", "relative_pct"):
        values = [multiple(v, unit, l) for v in small for l in LANGS if l != "en"]
        text += f"At 0.5B across seeds 0/1, non-English/English slopes span {min(values):.2f}–{max(values):.2f}× in {unit}. "
    text += "The 0.5B relative ordering is " + " > ".join(small[0]["relative_pct"]["rank_descending"]) + ". "
    if "bits/byte" not in units:
        text += "The fractional language gaps shrink, especially for 0.5B romanized Hindi, but the absolute "
        text += "byte-normalized ordering and gap are unmeasured until verified byte counts arrive; H0 remains undecided."
    else:
        text += ("In bits/byte, the 1.5B ordering is " + " > ".join(large["bits/byte"]["rank_descending"]) + ", "
                 + f"romanized Hindi/en={multiple(large, 'bits/byte', 'hi_latn'):.2f}× and sw/en="
                 + f"{multiple(large, 'bits/byte', 'sw'):.2f}×. The 0.5B byte ordering is "
                 + " > ".join(small[0]["bits/byte"]["rank_descending"]) + "; "
                 + "; ".join(f"seed {i}: hi_latn/en={multiple(v, 'bits/byte', 'hi_latn'):.2f}×, "
                              f"sw/en={multiple(v, 'bits/byte', 'sw'):.2f}×" for i, v in enumerate(small)) + ".")
    return text


def verify_three_numbers(data):
    """Independent scalar arithmetic on output values, suitable for report review."""
    large = data["series"]["apertus-1.5b|A|s0"]["subsets"]["tail"]["nats/token"]["languages"]["hi_latn"]
    erosion = large["erosion"][1:]
    weighted = sum(g * y for g, y in enumerate(erosion, 1)) / sum(g * g for g in range(1, len(erosion) + 1))
    small = data["series"]["apertus-0.5b|A|s1"]["subsets"]["tail"]
    token = small["nats/token"]["languages"]["hi_latn"]
    relative = [100 * (a / c - 1) for a, c in zip(token["levels"][1:], token["control_levels"][1:])]
    relative_slope = sum(g * y for g, y in enumerate(relative, 1)) / sum(g * g for g in range(1, len(relative) + 1))
    accumulation = data["claims"]["accumulation"]["apertus-1.5b|B|s0"]["units"]["nats/token"]["en"]
    reduction = 100 * (1 - accumulation["B_slope"] / accumulation["A_matched_slope"])
    checks = [
        {"series": "apertus-1.5b|A|s0", "subset": "tail", "unit": "nats/token", "language": "hi_latn",
         "quantity": "slope = sum(g * erosion[g]) / sum(g*g)", "recomputed": weighted, "stored": large["slope"]},
        {"series": "apertus-0.5b|A|s1", "subset": "tail", "unit": "relative_pct", "language": "hi_latn",
         "quantity": "slope = sum(g * 100 * (token_level[g]/token_R[g] - 1)) / sum(g*g)",
         "recomputed": relative_slope, "stored": small["relative_pct"]["languages"]["hi_latn"]["slope"]},
        {"series": "apertus-1.5b|B|s0", "subset": "tail", "unit": "nats/token", "language": "en",
         "quantity": "matched-g1/g2 accumulation reduction % = 100 * (1 - B/A)",
         "recomputed": reduction, "stored": accumulation["reduction_pct"]},
    ]
    for check in checks:
        check["absolute_error"] = abs(check["recomputed"] - check["stored"])
        if check["absolute_error"] > 1e-12:
            raise ValueError(f"independent output arithmetic failed: {check}")
    return checks


def write_markdown(data, output: Path):
    lines = ["# Phase 1: comparable-unit erosion (post-hoc)", "", data["verdict"], "", data["method"], "",
             "Every table identifies its model, arm, training seed, subset and unit. Slopes are per generation; "
             "relative slopes are percentage points of the contemporaneous R level per generation. "
             "Intervals resample documents, not training runs. Cross-language slope ratios use independent draws; "
             "A/S and A/B contrasts reuse paired draws within a language.", "",
             "## Regression against published results", "", "**PASS:** "
             "15 arm-A language/seed combinations: slopes, 95% CIs and g5 erosion reproduce SUMMARY.md "
             "to 3 decimals; RESULTS.md's two seed-0 main-table rows reproduce too.", ""]
    if data["pending_units"]:
        lines += ["**Incomplete byte analysis:** no byte/character/word measurement is inferred from tokens. "
                  "This explicit token-only run omits those units, fertility and EOS fractions.", "",
                  "Finish: `" + data["finish_command"] + "`", ""]
    lines += ["## Heldout counts and fertility", ""]
    headers = ["Language", "Subset", "Documents", "Targets", "Targets/byte", "Targets/character", "Targets/word", "Ends EOS"]
    rows = []
    for lang in LANGS:
        for subset, r in data["heldout"][lang].items():
            rows.append([lang, subset, r["n_documents"], r["n_targets"],
                         *[f"{r[k]:.5f}" if k in r else "pending" for k in
                           ("tokens_per_byte", "tokens_per_character", "tokens_per_word")],
                         f"{100*r['ends_with_eos_fraction']:.1f}%" if "ends_with_eos_fraction" in r else "pending"])
    lines += markdown_table(headers, rows) + [""]
    lines += ["## Claim checks (tail documents)", "",
              "Accumulation compares A and B over the same available generations (two at 1.5B, one at 0.5B). "
              "The shorter available 0.5B B run does not support a long-run accumulation claim.", ""]
    for key, views in data["claims"]["share_swap"].items():
        for unit, languages in views.items():
            lines += [f"### Share swap: {key}; tail; {unit}", ""]
            lines += markdown_table(["Language", "A slope", "S slope", "S−A [95% CI]", "Change % [95% CI]", "S g0 erosion"],
                                    [[l, f"{r['A_slope']:.5f}", f"{r['S_slope']:.5f}",
                                      fmt_ci(r["S_minus_A"], r["paired_difference_ci"], 5),
                                      fmt_ci(r["slope_change_pct"], r["slope_change_pct_ci"], 2),
                                      f"{r['S_gen0_erosion_vs_default_R']:.5f}"] for l, r in languages.items()]) + [""]
    for key, claim in data["claims"]["accumulation"].items():
        for unit, languages in claim["units"].items():
            lines += [f"### Accumulation: {key}; tail; {unit}; generations {claim['matched_generations']}", ""]
            lines += markdown_table(["Language", "Matched A slope", "B slope", "Reduction % [95% CI]", "B / English [95% CI]"],
                                    [[l, f"{r['A_matched_slope']:.5f}", f"{r['B_slope']:.5f}",
                                      fmt_ci(r["reduction_pct"], r["paired_reduction_pct_ci"], 2),
                                      fmt_ci(r["B_multiple_of_english"]["ratio"], r["B_multiple_of_english"]["ci"], 2)]
                                     for l, r in languages.items()]) + [""]
    for key, views in data["claims"]["english_only_spill"].items():
        for unit, languages in views.items():
            lines += [f"### English-only spill: {key}; tail; {unit}", ""]
            lines += markdown_table(["Language", "Slope [95% CI]", "% of English rate [95% CI]"],
                                    [[l, fmt_ci(r["slope"], r["ci"], 5),
                                      fmt_ci(r["percent_of_english_rate"]["point"], r["percent_of_english_rate"]["ci"], 2)]
                                     for l, r in languages.items()]) + [""]
    lines += ["## Every available lineage", ""]
    for key, s in data["series"].items():
        for subset, views in s["subsets"].items():
            for unit, view in views.items():
                lines += [f"### {key}; {subset}; {unit}; generations {s['generations'][1:]}", "",
                          "Slope order (descending): " + " > ".join(view["rank_descending"]) + ".", ""]
                lines += markdown_table(["Language", "Gen-0 level", "Slope [95% CI]", "Slope / English [95% CI]"],
                                        [[l, f"{r['gen0_level']:.5f}", fmt_ci(r["slope"], r["ci"], 5),
                                          fmt_ci(r["multiple_of_english"]["ratio"], r["multiple_of_english"]["ci"], 3)]
                                         for l, r in view["languages"].items()]) + [""]
                lines += markdown_table(["Generation", *LANGS], [[g, *[f"{view['languages'][l]['erosion'][g]:+.5f}" for l in LANGS]]
                                                               for g in s["generations"]]) + [""]
    lines += ["## Limitations", "", *["- " + item for item in data["limitations"]], ""]
    (output / "units.md").write_text("\n".join(lines))


def write_figure(data, output: Path):
    """Requested export artifacts only; never open a browser or start a server."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    units = data["units"]
    fig, axes = plt.subplots(len(units), 2, figsize=(11, 2.65 * len(units)), squeeze=False)
    colors = {0: "#2467ad", 1: "#dc7628"}
    x = np.arange(len(LANGS))
    for ui, unit in enumerate(units):
        for mi, (_, model) in enumerate(SERIES):
            ax = axes[ui, mi]
            keys = [k for k, s in data["series"].items() if s["model"] == model and s["arm"] == "A"]
            for key in keys:
                s = data["series"][key]
                rows = s["subsets"]["tail"][unit]["languages"]
                values = np.array([rows[l]["multiple_of_english"]["ratio"] for l in LANGS])
                cis = np.array([rows[l]["multiple_of_english"]["ci"] for l in LANGS])
                shift = (s["seed"] - 0.5) * 0.13 if len(keys) > 1 else 0
                ax.errorbar(x + shift, values, yerr=np.maximum(0, np.array([values - cis[:, 0], cis[:, 1] - values])),
                            fmt="o", markersize=4, capsize=3, color=colors[s["seed"]], label=f"seed {s['seed']}")
            ax.axhline(1, color="gray", linewidth=0.8, linestyle="--")
            ax.set_xticks(x, LANGS)
            ax.set_title(f"{model}; A; tail; {unit}", fontsize=10)
            ax.set_ylabel("Slope / English slope")
            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle("Post-hoc unit audit: five-generation erosion relative to English\n"
                 "95% document-bootstrap intervals; independent draws across languages", fontsize=12)
    fig.tight_layout(rect=(0, 0.015, 1, 0.955))
    fig.text(0.02, 0.005, "Units change denominators, not saved NLL sums; EOS loss remains included.", fontsize=8)
    fig.savefig(output / "units_slopes.png", dpi=180)
    fig.savefig(output / "units_slopes.pdf")
    plt.close(fig)


def write_report(data, output: Path):
    lines = ["# Task 3.3: erosion in comparable units", "", data["verdict"], "",
             "Date: 2026-11-15. All new views are post-hoc. "
             "Source of every numerical result below: `units.json` in this directory.", "",
             "## Status and reproducibility", "", "The default `erosion_slope` denominator reproduces the prior "
             "implementation exactly, including its bootstrap draws. Published arm-A slopes, intervals and "
             "generation-5 erosion pass a three-decimal regression for both model sizes and both available "
             "0.5B seeds (15 language/seed combinations); the RESULTS.md seed-0 table also passes.", "",
             "Token/relative command: `" + data["token_command"] + "`", "",
             "Full byte/character/word analysis and figure command: `" + data["finish_command"] + "`", "",
             "The full command requires all six per-document arrays in each language's JSON or NPZ file "
             "under `runs/analysis/phase1/heldout/`. It fails before writing results on missing arrays, invalid "
             "counts, conflicting JSON/NPZ files, or any `n_targets != doc_n`. It checks every available "
             "evaluation for identical ordered `doc_n` and tail flags, including both model sizes, arms and seeds.", ""]
    if data["pending_units"]:
        lines += ["**Incomplete:** byte/character/word views, measured fertility, EOS fractions and the requested "
                  "five-unit figure await the verified heldout files. No estimates substitute for them. "
                  "The token and relative views cover every available nonsmoke arm, including R, both seeds "
                  "where available, and tail/head/all subsets.", ""]
    else:
        lines += ["**Complete:** token, byte, character, word and relative views cover every available nonsmoke "
                  "arm (including R), every available seed and tail/head/all subsets. "
                  "The requested five-unit figure is `units_slopes.png` and `units_slopes.pdf`.", ""]
    lines += ["## Ordering and gap verdict", ""]
    for key, views in data["claims"]["ordering"].items():
        lines += [f"### {key}; tail; five generations", ""]
        for unit, view in views.items():
            ratios = view["multiple_of_english"]
            lines += [f"{unit}: " + " > ".join(view["rank_descending"]) + "; " +
                      ", ".join(f"{l}/en {fmt_ci(ratios[l]['ratio'], ratios[l]['ci'], 2)}" for l in LANGS if l != "en") + ".", ""]
    lines += ["The relative view is unit invariant for each fixed document sample: the shared denominator "
              "cancels in `(arm−R)/R`. Thus its ordering answers fractional damage to the language's own "
              "control level; it does not settle whether the absolute cross-language gap survives byte "
              "normalization. " + ("The H0 tokenization-artifact verdict remains pending byte counts."
                                     if data["pending_units"] else "See the measured byte ordering above for the H0 comparison."), "",
              "## Reassessment of RESULTS.md sections 2–4", ""]
    for key, views in data["claims"]["share_swap"].items():
        for unit, languages in views.items():
            lines += [f"Share swap, {key}, tail, {unit}: " + "; ".join(
                f"{l} {r['A_slope']:.5f}→{r['S_slope']:.5f} ({r['slope_change_pct']:+.2f}%, "
                f"paired difference CI [{r['paired_difference_ci'][0]:+.5f}, {r['paired_difference_ci'][1]:+.5f}])"
                for l, r in languages.items()) + ".", ""]
    lines += ["The swapped gen-0 baseline is compared with default-share R, as in the published analysis. "
              "Its nonzero baseline erosion is retained and tabulated. A forced-origin slope therefore "
              "includes this baseline offset; these comparisons do not isolate a baseline-adjusted share "
              "effect. Overlapping marginal CIs alone are not a test of no share effect. "
              "The paired document contrasts quantify the small differences without claiming an effect "
              "over training-run variability or outside the 10%↔15% swap.", ""]
    for key, claim in data["claims"]["accumulation"].items():
        for unit, languages in claim["units"].items():
            lines += [f"Accumulation, {key}, tail, {unit}, matched generations {claim['matched_generations']}: " + "; ".join(
                f"{l} A={r['A_matched_slope']:.5f}, B={r['B_slope']:.5f}, reduction {r['reduction_pct']:.1f}%, "
                f"B/en={r['B_multiple_of_english']['ratio']:.2f}"
                for l, r in languages.items()) + ".", ""]
    lines += ["Accumulation reduces measured erosion in all available languages, not only English. "
              "The 1.5B English B slope also has a document-bootstrap CI above zero in the published token "
              "view, so 'within R noise' is not supported by that interval. There is one B seed and only "
              "one available B generation at 0.5B; long-run protection and between-run uncertainty remain open.", ""]
    for key, views in data["claims"]["english_only_spill"].items():
        for unit, languages in views.items():
            lines += [f"English-only spill, {key}, tail, {unit}: " + "; ".join(
                f"{l} {r['slope']:+.5f}/generation, "
                f"{fmt_ci(r['percent_of_english_rate']['point'], r['percent_of_english_rate']['ci'], 1)}% of English's rate"
                for l, r in languages.items() if l != "en") + ".", ""]
    lines += ["## Fertility, baseline and EOS", "", "`units.md` lists target tokens per byte, character and word "
              "on tail, head and all documents; each model/arm/seed table includes gen-0 levels in each "
              "available unit. The numerator includes EOS NLL where an EOS target exists. EOS contributes "
              "zero decoded bytes/characters/words, so byte-normalized losses cannot separate content and "
              "stop loss. EOS-separated, per-position evaluation requires Phase 2.", ""]
    for lang, subsets in data["heldout"].items():
        r = subsets["tail"]
        if "ends_with_eos_fraction" in r:
            lines += [f"{lang}, tail: {100*r['ends_with_eos_fraction']:.1f}% end with EOS; "
                      f"targets/byte={r['tokens_per_byte']:.5f}, targets/character={r['tokens_per_character']:.5f}, "
                      f"targets/word={r['tokens_per_word']:.5f}.", ""]
    lines += ["## Interpretation and next step", "", "Document-bootstrap intervals condition on the saved training "
              "runs. They are not evidence of training-seed equivalence. The relative analysis changes the "
              "question from absolute loss added per text unit to loss added as a fraction of the language's "
              "own contemporaneous control loss. Keep both views. " +
              ("Finish the verified byte analysis before deciding H0 or spending on a mechanism study."
               if data["pending_units"] else "Use the byte-normalized gap together with the capping and seed audits to choose Phase 2; "
               "these aggregate losses alone cannot identify a stopping or position mechanism."), "",
              "## Validation", "", "The synthetic four-document fixture exercises JSON and NPZ byte inputs, "
              "mismatch/missing failures, ratio-of-sums byte slopes and bootstrap intervals, and the "
              "unit-invariant relative view. Regression checks run before analysis output is written. "
              "The output JSON excludes nonfinite values and stores source paths and bootstrap settings.", ""]
    lines += ["Test command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
              ".venv/bin/python -m pytest -q tests`. The focused owned tests are `tests/test_stats.py`.", "",
              "Three independently checked numbers from the output JSON:", ""]
    lines += markdown_table(["Series; subset; language; unit", "Arithmetic", "Recomputed", "Stored", "Absolute error"],
                            [[f"{c['series']}; {c['subset']}; {c['language']}; {c['unit']}", c["quantity"],
                              f"{c['recomputed']:.10f}", f"{c['stored']:.10f}", f"{c['absolute_error']:.3g}"]
                             for c in data["verification"]]) + [""]
    (output / "units_report.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token-only", action="store_true", help="explicitly omit heldout-dependent units")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261115)
    ap.add_argument("--volume-dir", type=Path, default=ROOT / "runs/volume/runs")
    ap.add_argument("--heldout-dir", type=Path, default=ROOT / "runs/analysis/phase1/heldout")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "runs/analysis/phase1")
    args = ap.parse_args()
    if args.n_boot < 2:
        ap.error("--n-boot must be at least 2")
    series = load_series(args.volume_dir)
    references = validate_evals(series)
    heldout, heldout_paths = {}, {}
    if not args.token_only:
        for lang in LANGS:
            heldout[lang], heldout_paths[lang] = load_heldout(args.heldout_dir, lang, references[lang][0])
    regression = regression_check(series, ROOT / "docs/RESULTS.md", ROOT / "runs/results/SUMMARY.md")
    analysis, internal, units = compute_analysis(series, heldout, n_boot=args.n_boot, bootstrap_seed=args.bootstrap_seed)
    claims = claim_checks(series, analysis, internal, heldout, n_boot=args.n_boot,
                          bootstrap_seed=args.bootstrap_seed, units=units)
    command = f"{ROOT}/.venv/bin/python {ROOT}/scripts/phase1_units.py"
    data = {
        "schema_version": 1, "date": "2026-11-15", "post_hoc": True,
        "method": "Saved per-document NLL sums divided by summed target/text counts, arm minus same-seed "
                  "real-only R at each generation. Relative erosion = 100 × (sum NLL_arm / sum NLL_R − 1). "
                  "Slopes fit generations 1..G through the origin. The same document draw is paired across "
                  "generations, arms and units within a language/subset; language RNG streams are independent.",
        "bootstrap": {"draws": args.n_boot, "seed": args.bootstrap_seed, "ci_percentiles": [2.5, 97.5],
                      "seed_sequence": "[bootstrap_seed, language_index_in_LANGS, subset_index_in_tail_head_all]",
                      "regression_draws": 1000, "regression_seed": 0},
        "units": units, "pending_units": [u for u in UNITS if u not in units],
        "relative_gen0_level_definition": "percent of same-generation default-share R level (100 means equal)",
        "token_command": command + " --token-only", "finish_command": command,
        "source_volume": str(args.volume_dir), "heldout_source_paths": heldout_paths,
        "regression": regression, "heldout": heldout_summary(references, heldout),
        "series": analysis, "claims": claims,
        "verdict": verdict_paragraph(analysis, units),
        "limitations": [
            "All new unit views and comparisons are post-hoc; the preregistered metric remains tail nats/token.",
            "Bootstrap CIs resample heldout documents, not training runs; 1.5B and B have one training seed.",
            "Byte/character/word denominators exclude special-token text, but NLL sums include final EOS loss "
            "for documents ending in EOS. EOS-separated content loss requires per-position evaluation.",
            "Cross-language percentile ratio intervals are unstable when the English slope CI crosses zero; "
            "these are flagged and not evidence of a stable multiplicative effect. R/R slopes have undefined ratios.",
            "Share-swap S has a different gen-0 baseline from default R; the published forced-origin "
            "comparison retains that initial offset. The swap covers only 10% and 15% shares.",
            "Relative erosion cancels a fixed denominator within a language and is therefore unit invariant; "
            "its magnitude is relative to that language's own control loss, not absolute damage per text unit.",
            "The models use different learning rates; differences between model sizes are confounded with learning rate.",
            "No model weights, GPU, network dataset downloads or existing-result mutations are used.",
        ],
    }
    data["verification"] = verify_three_numbers(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "units.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    write_markdown(data, args.output_dir)
    write_report(data, args.output_dir)
    if not args.token_only:
        write_figure(data, args.output_dir)
    print(f"Wrote {len(series)} lineages, {len(units)} units, tail/head/all to {args.output_dir}")
    if args.token_only:
        print("PENDING: verified byte/character/word counts and figure. Finish with: " + command)


if __name__ == "__main__":
    main()
