"""Offline, incremental Phase 2 paper analysis. Never loads weights or contacts services.

Run: .venv/bin/python scripts/phase2_analyze.py
Inputs are read-only; derived JSON, Markdown and figures live in runs/analysis/phase2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import BadZipFile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.phase1_units import UNITS, load_heldout, percentile_ci, subset_mask
from scripts.phase1_capping import wilson
from collapse import config as C
from collapse.chain import gen_dir
from collapse.stats import erosion_slope
import numpy as np

UNITS_USED = ("nats/token", "bits/byte", "bits/character")
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ZeroDivisionError, BadZipFile)


def pending(reason):
    return {"status": "pending", "reason": str(reason)}


def clean(value):
    """Strict JSON: historical text stats contain NaN for inapplicable scripts."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def validate_pair(a, r):
    for ev in (a, r):
        n, tail, loss = (np.asarray(ev[k]) for k in ("doc_n", "tail", "doc_sum"))
        if (n.ndim != 1 or not len(n) or tail.shape != n.shape or loss.shape != n.shape
                or tail.dtype != np.bool_ or np.any(n <= 0) or np.any(n != np.floor(n))
                or not np.all(np.isfinite(n)) or not np.all(np.isfinite(loss))):
            raise ValueError("invalid held-out document arrays")
    if any(not np.array_equal(a[k], r[k]) for k in ("doc_n", "tail")):
        raise ValueError("paired doc_n/tail mismatch; document identity/order cannot be inferred")


def paired_summary(a, r, denominator, mask, *, scale=1., n_boot=1000, seed=0):
    """Ratio of sums, with the SAME document draws in both arms and denominators.

    One-generation erosion is stats.erosion_slope's G=1 special case. Document
    CIs condition on the trained checkpoints; they are not seed uncertainty.
    """
    validate_pair(a, r)
    denominator, mask = np.asarray(denominator, float), np.asarray(mask, bool)
    if denominator.shape != np.asarray(a["doc_n"]).shape or mask.shape != denominator.shape:
        raise ValueError("denominator/mask shape mismatch")
    if np.any(denominator <= 0) or not np.all(np.isfinite(denominator)):
        raise ValueError("denominators must be finite and positive")
    idx = np.flatnonzero(mask)
    if not len(idx):
        return pending("empty held-out subset")
    aa, rr = np.asarray(a["doc_sum"]), np.asarray(r["doc_sum"])
    rng = np.random.default_rng(seed)
    draws = rng.choice(idx, size=(n_boot, len(idx)), replace=True)
    sums_a, sums_r, ds = aa[draws].sum(1), rr[draws].sum(1), denominator[draws].sum(1)
    a0, r0, d0 = aa[idx].sum(), rr[idx].sum(), denominator[idx].sum()
    av, rv = {**a, "tail": mask}, {**r, "tail": mask}
    stat = erosion_slope([{"l": av}] * 2, [{"l": rv}] * 2, "l", n_boot=n_boot,
                         seed=seed, denominator=denominator)
    def interval(point, boots):
        return {"estimate": float(point), "ci95": percentile_ci(boots)}
    relative = (interval((a0-r0)/r0, (sums_a-sums_r)/sums_r)
                if r0 > 0 and np.all(sums_r > 0) else pending("zero reference NLL"))
    return {"status": "available", "n_documents": len(idx),
            "level": interval(scale*a0/d0, scale*sums_a/ds),
            "reference_level": interval(scale*r0/d0, scale*sums_r/ds),
            "erosion": {"estimate": scale*stat["slope"], "ci95": (scale*np.asarray(stat["ci"])).tolist()},
            "relative_erosion": relative}


class Inputs:
    """Read volume pulls or diagnostics nested/embedded in launch receipts."""
    def __init__(self, repo):
        self.repo = Path(repo)
        self.hashes, self.receipts, self.embedded, self.warnings = {}, [], {}, []
        self.conflicting_payloads = set()
        launches = self.repo / "runs/analysis/phase2/gate-launches"
        for path in sorted(launches.glob("*.json")):
            try:
                receipt = self.read(path)
                self.receipts.append({"path": str(path.relative_to(self.repo)), "content": receipt})
                for rel, content in receipt.get("files", {}).items():
                    key = str(Path(rel))
                    if key in self.embedded and self.embedded[key] != content:
                        self.conflicting_payloads.add(key)
                        raise ValueError(f"conflicting receipt payload: {key}")
                    self.embedded[key] = content
            except ERRORS as exc:
                self.warnings.append(f"{path}: {exc}")

    def read(self, path):
        raw = path.read_bytes()
        self.hashes[str(path.relative_to(self.repo))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def load(self, directory, filename):
        rel = (directory / filename).relative_to(self.repo / "runs/volume")
        if str(rel) in self.conflicting_payloads:
            raise ValueError(f"conflicting receipt payloads for {rel}")
        candidates = [directory / filename, self.repo / "runs/analysis/phase2/gate-launches" / rel]
        found = [self.read(p) for p in candidates if p.exists()]
        if str(rel) in self.embedded:
            content = self.embedded[str(rel)]
            found.append(json.loads(content) if isinstance(content, str) else content)
        if not found:
            raise FileNotFoundError(f"awaiting {rel}")
        if any(clean(v) != clean(found[0]) for v in found[1:]):
            raise ValueError(f"conflicting pulls/receipts for {rel}")
        return found[0]

    def optional(self, directory, filename):
        try:
            return {"status": "available", "data": self.load(directory, filename)}
        except ERRORS as exc:
            return pending(exc)

    def curvature_paths(self, directory):
        rel = directory.relative_to(self.repo / "runs/volume")
        names = {p.name for p in directory.glob("curvature_*.json")}
        names.update(p.name for p in (self.repo / "runs/analysis/phase2/gate-launches" / rel).glob("curvature_*.json"))
        names.update(Path(k).name for k in self.embedded if Path(k).parent == rel and Path(k).name.startswith("curvature_"))
        return sorted(names)


def language_metrics(a, r, native, heldout, lang, n_boot, seed):
    validate_pair(a, a if r is None else r)
    counts = {"n_targets": np.asarray(a["doc_n"])}
    metadata_status = pending("held-out counts absent")
    try:
        metadata, paths = load_heldout(heldout, lang, counts["n_targets"])
        counts.update(metadata)
        metadata_status = {"status": "available", "paths": paths}
    except ERRORS as exc:
        metadata_status = pending(exc)
    result = {"status": "available" if r is not None else "partial", "metadata": metadata_status, "subsets": {}}
    for si, subset in enumerate(("tail", "all")):
        mask = subset_mask(np.asarray(a["tail"]), subset)
        values = {}
        for unit in UNITS_USED:
            field, scale = UNITS[unit]
            if field not in counts:
                values[unit] = pending(metadata_status["reason"])
                continue
            value = paired_summary(a, a if r is None else r, counts[field], mask,
                                   scale=scale, n_boot=n_boot, seed=seed+si)
            if r is None and value["status"] == "available":
                value["status"] = "partial"
                for name in ("reference_level", "erosion", "relative_erosion"):
                    value[name] = pending("matching R1 control not pulled")
            if native is None:
                value["vs_native_A"] = pending("native A1 unavailable")
            else:
                try:
                    effect = paired_summary(a, native, counts[field], mask, scale=scale, n_boot=n_boot, seed=seed+si)
                    value["vs_native_A"] = effect.get("erosion", effect)
                except ERRORS as exc:
                    value["vs_native_A"] = pending(exc)
            values[unit] = value
        result["subsets"][subset] = values
    return result


def seed_band(inputs):
    """Use gen-1 A-minus-same-seed-R spread, never substitute a multi-gen slope."""
    method = ("Absolute seed-1 minus seed-0 Phase 1 0.5B A gen-1 tail erosion from "
              "units.json series/subsets/tail/<unit>/languages/<lang>/erosion[1]. "
              "Audit verdict checked in seed_audit.json. This two-seed descriptive range "
              "is not an estimate or CI of run variance; no slope-to-gen1 substitution.")
    try:
        audit = inputs.read(inputs.repo / "runs/analysis/phase1/seed_audit.json")
        if audit.get("verdict") == "contaminated":
            raise ValueError("Phase 1 audit reports contamination")
        units = inputs.read(inputs.repo / "runs/analysis/phase1/units.json")
        bands = {}
        for lang in C.LANGS:
            bands[lang] = {}
            for unit in UNITS_USED:
                try:
                    points = [units["series"][f"apertus-0.5b|A|s{s}"]["subsets"]["tail"][unit]["languages"][lang]["erosion"][1]
                              for s in (0, 1)]
                    bands[lang][unit] = {"status": "available", "seed_erosions": points,
                                         "band": abs(points[1]-points[0])}
                except ERRORS as exc:
                    bands[lang][unit] = pending(exc)
        return {"status": "available", "method": method, "audit_verdict": audit.get("verdict"), "languages": bands}
    except ERRORS as exc:
        return {**pending(exc), "method": method}


def phase2_seed_band(cells, phase1):
    """Prefer Phase 2's own native-recipe seeds (0 from the gate, 1-2 from p2seed-native-v1).

    Band = max - min of tail A1-minus-same-seed-R1 erosion over the available seeds (needs >= 2),
    per language and unit. Falls back to the Phase 1 band where fewer than two seeds are in.
    """
    keys = ["p2gate-native-v1|P2_A|s0"] + [f"p2seed-native-v1|P2_A|s{s}" for s in (1, 2)]
    out = {**phase1, "phase1_fallback": phase1, "languages": {}}
    used_any = False
    for lang in C.LANGS:
        out["languages"][lang] = {}
        for unit in UNITS_USED:
            points = []
            for key in keys:
                try:
                    v = cells[key]["languages"][lang]["subsets"]["tail"][unit]["erosion"]["estimate"]
                    points.append(float(v))
                except (KeyError, TypeError, ValueError):
                    pass
            if len(points) >= 2:
                used_any = True
                out["languages"][lang][unit] = {"status": "available", "source": "phase2",
                                                "seed_erosions": points, "band": max(points) - min(points)}
            else:
                fallback = phase1.get("languages", {}).get(lang, {}).get(unit, pending("no seed band"))
                out["languages"][lang][unit] = {**fallback, "source": "phase1"} if isinstance(fallback, dict) else fallback
    if used_any:
        out["status"] = "available"
        out["method"] = ("Phase 2 native recipe, seeds 0/1/2 (p2gate-native-v1 s0, p2seed-native-v1 s1-2): "
                         "band = max-min of gen-1 tail A1-minus-same-seed-R1 erosion over available seeds; "
                         "Phase 1 two-seed band used where fewer than two Phase 2 seeds exist. "
                         "Descriptive range, not a CI. ") + phase1.get("method", "")
    return out


def sampling_arrays(path, *, close_capped, eos_ids):
    """Exact retained-array hazards, accounting for the final budget-trimmed doc.

    As in phase1_capping, generated exposure excludes invented closure tokens;
    right-censored exposure includes natural EOS. Unlike decoded previews, flags
    identify censoring exactly and the retained last EOS can be inspected.
    """
    with np.load(path, allow_pickle=False) as z:
        offsets, starts, tokens = z["offsets"], z["loss_start"], z["tokens"]
        lengths = np.diff(offsets)-starts
        if (len(offsets) != len(starts)+1 or offsets[0] != 0 or offsets[-1] != len(tokens)
                or np.any(lengths <= 0) or np.any(starts < 0)):
            raise ValueError("invalid synthetic offsets/loss_start")
        n = len(lengths)
        if not n:
            return pending("empty synthetic arrays")
        stops = np.isin(tokens[offsets[1:]-1], eos_ids)
        common = {"status": "available", "source": str(path), "docs": n,
                  "mean_length": float(lengths.mean()), "median_length": float(np.median(lengths)),
                  "length_unit": "retained loss tokens, includes any retained EOS",
                  "loss_tokens": int(lengths.sum()), "eos_rate": float(stops.mean()),
                  "as_trained_stop_hazard": float(stops.sum()/lengths.sum())}
        if "capped" not in z:
            return {**common, "capping": pending("legacy NPZ lacks capped flags"),
                    "censoring_corrected_stop_hazard": None}
        caps = z["capped"]
        if caps.shape != lengths.shape or caps.dtype != np.bool_:
            raise ValueError("invalid capped flags")
        # Only closed cap-exhausted docs have an invented EOS. Budget trimming
        # can remove it, in which case there is no closure token to subtract.
        fake = caps & stops & close_capped
        generated = lengths-fake
        natural = ~caps & stops
        return {**common, "capping": {"status": "available"}, "capped_fraction": float(caps.mean()),
                "capped_docs": int(caps.sum()), "capped_wilson95": wilson(int(caps.sum()), n),
                "natural_eos_rate": float(natural.mean()), "budget_censored_docs": int((~caps & ~stops).sum()),
                "generated_tokens": int(generated.sum()), "fake_eos_tokens": int(fake.sum()),
                "capped_loss_token_share": float(lengths[caps].sum()/lengths.sum()),
                "censoring_corrected_stop_hazard": float(natural.sum()/generated.sum()),
                "hazard_unit": "stops/token; corrected exposure includes natural EOS, excludes invented EOS"}


def sampling_summary(meta, close_capped):
    n, total = meta["docs"], meta["loss_tokens"]
    if n <= 0 or total <= 0:
        return pending("empty sample statistics")
    out = {"status": "partial", "docs": n, "loss_tokens": total,
           "mean_length": total/n, "median_length": None,
           "pending": ["median requires synth arrays", "exact EOS and hazards require retained final token IDs"],
           "reported": meta}
    k = meta.get("capped_docs")
    if k is None and "capped_fraction" in meta:
        k = int(round(n*meta["capped_fraction"]))
    if k is not None:
        if not 0 <= k <= n:
            raise ValueError("capped_docs outside sample size")
        exposure = total-k if close_capped else total
        if exposure <= 0:
            raise ValueError("nonpositive generated exposure")
        out.update(capped_docs=k, capped_fraction=k/n, capped_wilson95=wilson(k, n),
                   eos_rate_bounds=[max(0, (n if close_capped else n-k)-1)/n,
                                    (n if close_capped else n-k)/n],
                   as_trained_stop_hazard_bounds=[max(0, (n if close_capped else n-k)-1)/total,
                                                  (n if close_capped else n-k)/total],
                   censoring_corrected_stop_hazard_bounds=[max(0, n-k-1)/(exposure+int(close_capped)),
                                                           (n-k)/exposure],
                   bounds_note="At most the final budget-trimmed document loses EOS. No median/EOS imputation.")
    else:
        out["capping"] = pending("summary lacks capped flags/counts")
    return out


def sampling_cell(inputs, directory, phase, lang):
    path = directory / f"synth_{lang}.npz"
    try:
        if path.exists():
            manifest = inputs.optional(directory, "sampler_manifest.json").get("data", {})
            cfg = inputs.optional(directory, "ckpt/config.json").get("data", {})
            stops = manifest.get("stop_ids", cfg.get("eos_token_id"))
            if stops is None:
                audit = inputs.read(inputs.repo / "runs/analysis/phase1/stop_audit.json")
                stops = audit["configs"]["cached_config"]["content"]["eos_token_id"]
            from scripts.phase1_stop_audit import eos_ids
            with path.open("rb") as handle:
                inputs.hashes[str(path.relative_to(inputs.repo))] = hashlib.file_digest(handle, "sha256").hexdigest()
            return sampling_arrays(path, close_capped=phase.sample.close_capped, eos_ids=eos_ids(stops))
        # The sampler JSON can be overwritten on resume. Prefer immutable done
        # and train sample snapshots, merge only missing language/metadata fields.
        meta, sources = {}, []
        for filename in ("sample_stats.json", "train.json", "done.json"):
            data = inputs.optional(directory, filename).get("data", {})
            entry = (data if filename == "sample_stats.json" else data.get("sample", {})).get(lang, {})
            if entry:
                meta.update(entry)
                sources.append(filename)
        if not meta:
            return pending("sample arrays/statistics not pulled (terminal generations need not sample)")
        return {**sampling_summary(meta, phase.sample.close_capped), "sources": sources}
    except ERRORS as exc:
        return pending(exc)


def position_contrast(a, r, heldout, lang, *, n_boot, seed):
    from scripts.phase2_positions import compare_evals
    result = compare_evals({lang: a}, {lang: r})["languages"][lang]
    metadata = None
    try:
        metadata, _ = load_heldout(heldout, lang, np.asarray(a["doc_n"]))
    except ERRORS:
        pass
    ap, rp = a["position_metrics"], r["position_metrics"]
    for subset in ("tail", "head", "all"):
        mask = subset_mask(np.asarray(a["tail"]), subset)
        parts = [("content", ap["doc_content_sum"], rp["doc_content_sum"], ap["doc_content_n"]),
                 ("eos", ap["doc_eos_sum"], rp["doc_eos_sum"], ap["doc_eos_n"])]
        for j, bounds in enumerate(ap["buckets"]):
            parts.append((f"position:{bounds[0]}-{bounds[1]}", np.asarray(ap["doc_bucket_sum"])[:, j],
                          np.asarray(rp["doc_bucket_sum"])[:, j], np.asarray(ap["doc_bucket_n"])[:, j]))
        summaries = {}
        for label, aa, rr, counts in parts:
            counts, aa, rr = np.asarray(counts), np.asarray(aa), np.asarray(rr)
            valid = mask & (counts > 0)
            ea, er = {**a, "doc_sum": aa.tolist()}, {**r, "doc_sum": rr.tolist()}
            # Empty components have no conditional per-target loss, but zero
            # additive contribution to the full-document loss.
            conditional = paired_summary(ea, er, np.maximum(counts, 1), valid,
                                          n_boot=n_boot, seed=seed)
            contributions = {}
            for unit in UNITS_USED:
                field, scale = UNITS[unit]
                den = np.asarray(a["doc_n"]) if field == "n_targets" else (metadata or {}).get(field)
                if den is None:
                    contributions[unit] = pending("byte/char counts unavailable")
                else:
                    contributions[unit] = paired_summary(ea, er, den, mask, scale=scale, n_boot=n_boot, seed=seed)
            summaries[label] = {"conditional_nats_per_target": conditional, "additive_contribution": contributions}
        result[subset]["paired_ci"] = summaries
        buckets = result[subset]["positions"]
        late = buckets[-1]["total"]["erosion_nats_per_target"]
        earlier = [b["total"]["erosion_nats_per_target"] for b in buckets[:-1]
                   if b["total"]["erosion_nats_per_target"] is not None]
        eos = result[subset]["eos"]["erosion_nats_per_target"]
        content = result[subset]["content"]["erosion_nats_per_target"]
        result[subset]["h_stop_descriptive"] = {
            "late_exceeds_all_earlier_buckets": late > max(earlier) if late is not None and earlier else None,
            "eos_exceeds_content": eos > content if eos is not None and content is not None else None,
            "interpretation": "Exploratory concentration check; full-softmax content loss is not stop-conditioned content loss."}
    return {"status": "available", "subsets": result,
            "unit_note": "Components are nats/own-target; byte/char views are additive contributions per whole-document byte/char. EOS has zero text bytes."}


def ranks(x):
    """Average ranks, including ties; no optional SciPy dependency."""
    x = np.asarray(x)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-counts+(counts-1)/2)[inv].astype(float)


def spearman(x, y):
    x, y = ranks(x), ranks(y)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def curvature_association(blob, a, r, lang, *, n_boot=1000, seed=0):
    validate_pair(a, r)
    records = blob["languages"][lang]["documents"]
    indices = [d["doc_index"] for d in records]
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate curvature document IDs")
    for i, d in zip(indices, records):
        if (type(i) is not int or not 0 <= i < len(a["doc_n"])
                or d["target_count"] != a["doc_n"][i] or d["tail"] != a["tail"][i]):
            raise ValueError("curvature IDs/counts/tail do not match eval order")
    records = [d for d in records if d["tail"]]
    idx = np.array([d["doc_index"] for d in records], dtype=int)
    x = np.array([d["hessian"]["trace"] for d in records], float)
    y = ((np.asarray(a["doc_sum"])-np.asarray(r["doc_sum"]))/np.asarray(a["doc_n"]))[idx]
    if not np.all(np.isfinite(x)):
        raise ValueError("nonfinite curvature trace")
    rho = spearman(x, y)
    if rho is None:
        return pending("need at least three nonconstant paired tail-document curvature/erosion values")
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = rng.integers(len(idx), size=len(idx))
        value = spearman(x[draw], y[draw])
        if value is not None:
            boots.append(value)
    return {"status": "available", "n": len(idx), "doc_indices": idx.tolist(),
            "spearman": rho, "ci95": percentile_ci(boots) if boots else None,
            "valid_bootstrap_draws": len(boots), "threshold": .2, "below_threshold": rho < .2,
            "exploratory": True, "small_n": len(idx) < 30,
            "parameter_subset": blob.get("parameter_subset"),
            "probe_counts": sorted({d["hessian"]["probe_count"] for d in records}),
            "note": "Gen-0 Hessian trace vs native A1-minus-R1 nats/token on original tail IDs. Document CI excludes probe noise and run uncertainty; restricted blocks are not whole-model curvature."}


def familiarity_regression(a, r, g0, metadata, rare=None, *, unit="bits/byte", n_boot=1000, seed=0,
                           language_groups=None):
    """Equal-document OLS; paired bootstrap refits, stratified by tail membership."""
    validate_pair(a, r)
    validate_pair(a, g0)
    field, scale = UNITS[unit]
    denominator = np.asarray(a["doc_n"] if field == "n_targets" else metadata[field], float)
    y = (np.asarray(a["doc_sum"])-np.asarray(r["doc_sum"]))/denominator*scale
    if "n_bytes" in metadata:
        familiarity = np.asarray(g0["doc_sum"])/metadata["n_bytes"]/np.log(2)
        familiarity_unit = "gen0_bits_per_byte"
    else:
        familiarity = np.asarray(g0["doc_sum"])/np.asarray(a["doc_n"])
        familiarity_unit = "gen0_nats_per_token"
    columns = {"intercept": np.ones(len(y)), familiarity_unit: familiarity,
               "length_per_1000_tokens": np.asarray(a["doc_n"])/1000,
               "tail": np.asarray(a["tail"], float)}
    groups = np.zeros(len(y), dtype=int) if language_groups is None else np.asarray(language_groups)
    if groups.shape != y.shape:
        raise ValueError("language groups must follow document order")
    group_names = list(dict.fromkeys(groups.tolist()))
    if language_groups is not None:
        for group in group_names[1:]:
            columns[f"language:{group}"] = (groups == group).astype(float)
    rare_status = pending("per-document rare_word_rate unavailable; saved tail flag is not a rate")
    if rare is not None:
        rare = np.asarray(rare, float)
        if rare.shape != y.shape or not np.all(np.isfinite(rare)) or np.any((rare < 0) | (rare > 1)):
            raise ValueError("invalid per-document rare-word rate")
        columns["rare_word_rate"] = rare
        rare_status = {"status": "available"}
    names = list(columns)
    x = np.column_stack(list(columns.values()))
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite regression inputs")
    def fit(xx, yy):
        inverse = np.linalg.pinv(xx, rcond=1e-10)
        beta = inverse @ yy
        identified = np.diag(inverse @ xx) > 1-1e-7
        return beta, identified
    beta, identified = fit(x, y)
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero((groups == group) & (np.asarray(a["tail"]) == flag))
              for group in group_names for flag in (False, True)]
    boots = [[] for _ in names]
    for _ in range(n_boot):
        draw = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in strata])
        b, ok = fit(x[draw], y[draw])
        for j in range(len(names)):
            if ok[j]:
                boots[j].append(b[j])
    residual = y-x@beta
    total = np.sum((y-y.mean())**2)
    return {"status": "available", "unit": unit, "n_documents": len(y), "rank": int(np.linalg.matrix_rank(x)),
            "r_squared": float(1-residual@residual/total) if total > 0 else None,
            "rare_word_rate": rare_status,
            "language_reference": group_names[0] if language_groups is not None else None,
            "coefficients": {name: {"estimate": float(beta[j]) if identified[j] else None,
                                      "ci95": percentile_ci(boots[j]) if identified[j] and boots[j] else None,
                                      "identified": bool(identified[j]), "valid_draws": len(boots[j])}
                             for j, name in enumerate(names)},
            "note": "Exploratory equal-document OLS with length/tail covariates and language fixed effects when pooled; bootstrap stratified by language and tail, same sampled IDs for outcome and covariates. Null coefficients are nonidentifiable. Associations do not identify familiarity causally."}


def pooled_familiarity(a, r, g0, heldout, *, n_boot, seed):
    """Phase-1-style language-fixed-effect sensitivity in comparable byte units."""
    included, skipped, metadata, groups, rare = [], {}, {}, [], []
    for lang in C.LANGS:
        try:
            validate_pair(a[lang], r[lang])
            validate_pair(a[lang], g0[lang])
            meta, _ = load_heldout(heldout, lang, np.asarray(a[lang]["doc_n"]))
            metadata[lang] = meta
            included.append(lang)
            groups.extend([lang]*len(a[lang]["doc_n"]))
            rate = a[lang].get("rare_word_rate")
            if rate is None and (heldout / f"{lang}.npz").exists():
                with np.load(heldout / f"{lang}.npz", allow_pickle=False) as z:
                    if "rare_word_rate" in z:
                        rate = z["rare_word_rate"]
                    elif "n_rare_words" in z and "n_words" in z:
                        rate = z["n_rare_words"]/z["n_words"]
            rare.append(rate)
        except ERRORS as exc:
            skipped[lang] = str(exc)
    if len(included) < 2:
        return {**pending("need at least two aligned languages with byte counts/gen0/control"), "skipped": skipped}
    def stack(evals):
        return {key: np.concatenate([evals[l][key] for l in included]).tolist()
                for key in ("doc_sum", "doc_n", "tail")}
    counts = {key: np.concatenate([metadata[l][key] for l in included]) for key in ("n_bytes", "n_chars")}
    rates = np.concatenate(rare) if all(v is not None for v in rare) else None
    fitted = familiarity_regression(stack(a), stack(r), stack(g0), counts, rates,
                                    n_boot=n_boot, seed=seed, language_groups=groups)
    return {**fitted, "languages": included, "skipped": skipped}


def monotone_fit(y, increasing=True):
    """Unweighted isotonic least squares (pool adjacent violators)."""
    values = np.asarray(y, float)*(1 if increasing else -1)
    blocks = []
    for value in values:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b, a = blocks.pop(), blocks.pop()
            n = a[1]+b[1]
            blocks.append([(a[0]*a[1]+b[0]*b[1])/n, n])
    return np.repeat([v for v, n in blocks], [n for v, n in blocks])*(1 if increasing else -1)


def share_fit(shares, erosion):
    if len(shares) < 3:
        return pending("need at least three pulled shares; full sweep has four")
    order = np.argsort(shares)
    shares, y = np.asarray(shares)[order], np.asarray(erosion)[order]
    flat = np.full(len(y), y.mean())
    inc, dec = monotone_fit(y), monotone_fit(y, False)
    fits = {"flat": flat, "increasing": inc, "decreasing": dec}
    sse = {k: float(np.sum((y-v)**2)) for k, v in fits.items()}
    best = min(("increasing", "decreasing"), key=lambda k: sse[k])
    return {"status": "available", "shares": shares.tolist(), "erosion": y.tolist(),
            "fitted": {k: v.tolist() for k, v in fits.items()}, "sse": sse,
            "best_monotone": best, "sse_improvement": max(0., sse["flat"]-sse[best]),
            "spearman": spearman(shares, y), "n": len(y), "exploratory": True,
            "note": "Unweighted in-sample flat versus increasing/decreasing isotonic fits. Monotone has greater flexibility; SSE gain is descriptive, not evidence/significance. English share compensates Swahili; teacher and training shares vary together."}


def gate_decision(h0_present, effect_beyond_band, curvature_ranked):
    """Expose both the requested standalone rho cutoff and the original joint rule.

    Prompt §6 uses no-intervention-effect AND rho<.2. The task also explicitly
    requests 'kill if <0.2'; report that stricter rule without silently rewriting
    the original. None means pending, never a negative finding.
    """
    def decide(strict):
        if h0_present is False:
            return "kill"
        if curvature_ranked is False and (strict or effect_beyond_band is False):
            return "kill"
        if h0_present is True and (effect_beyond_band is True or curvature_ranked is True):
            if strict and curvature_ranked is None:
                return "pending"
            return "continue_exploratory"
        return "pending"
    verdict, original = decide(True), decide(False)
    text = {"kill": "Exploratory stop flag: retain the descriptive paper and fixes; this is not a mechanism refutation.",
            "continue_exploratory": "Exploratory signal clears this heuristic; mechanism identification still requires replication and validity checks.",
            "pending": "Pending: available pulls do not yet determine the gate."}
    return {"verdict": verdict, "plain_language": text[verdict], "original_plan_joint_verdict": original,
            "h0_byte_gap_present": h0_present, "effect_beyond_seed_band": effect_beyond_band,
            "curvature_ranked": curvature_ranked, "exploratory": True,
            "rule": "Requested strict cutoff: kill if byte gap absent or curvature below .2. Original prompt section 6: kill if byte gap absent OR (no intervention beyond seed band AND curvature below .2). Missing evidence stays pending.",
            "identification": "Bundled cap/length policies, shared native R for optimizer interventions, two historical seeds and restricted-block pilot do not meet THEORY_DRAFT C.4's stronger mechanism-identification gate."}


def independent_language_gap(a, r, heldout, lang, *, n_boot, seed):
    points, draws = [], []
    for j, ll in enumerate((lang, "en")):
        aa, rr = a[ll], r[ll]
        validate_pair(aa, rr)
        meta, _ = load_heldout(heldout, ll, np.asarray(aa["doc_n"]))
        idx = np.flatnonzero(aa["tail"])
        if not len(idx):
            raise ValueError("empty tail for language gap")
        d = meta["n_bytes"]
        diff = np.asarray(aa["doc_sum"])-np.asarray(rr["doc_sum"])
        sample = np.random.default_rng(np.random.SeedSequence([seed, j])).choice(idx, size=(n_boot, len(idx)))
        points.append(diff[idx].sum()/d[idx].sum()/np.log(2))
        draws.append(diff[sample].sum(1)/d[sample].sum(1)/np.log(2))
    ci = percentile_ci(draws[0]-draws[1])
    return {"status": "available", "estimate": points[0]-points[1], "ci95": ci,
            "gap_present": True if ci[0] > 0 or ci[1] < 0 else None,
            "ci_overlaps_zero": ci[0] <= 0 <= ci[1],
            "unit": "bits/byte", "contrast": f"native A1-minus-R1 tail erosion: {lang} minus en",
            "note": "Independent document draws across languages. Zero practical margin, exploratory unadjusted 95% CIs; overlapping zero does not establish equivalence."}


def build_analysis(repo=ROOT, *, n_boot=1000, seed=20261116):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    inputs = Inputs(repo)
    volume = inputs.repo / "runs/volume"
    heldout = inputs.repo / "runs/analysis/phase1/heldout"
    native_phase = C.PHASES["p2gate-native-v1"]
    native_a_dir = gen_dir(volume, native_phase, C.ARMS["P2_A"], 0, 1)
    native_r_dir = gen_dir(volume, native_phase, C.ARMS["P2_R"], 0, 1)
    native_a = inputs.optional(native_a_dir, "eval.json").get("data", {})
    native_r = inputs.optional(native_r_dir, "eval.json").get("data", {})
    cells = {}
    for phase_name, phase in C.PHASES.items():
        if not phase_name.startswith(("p2gate-", "p2share-", "p2seed-")):
            continue
        for arm_name in phase.arms:
            arm = C.ARMS[arm_name]
            for run_seed in phase.seeds:
                key = f"{phase_name}|{arm_name}|s{run_seed}"
                dirs = [gen_dir(volume, phase, arm, run_seed, g) for g in range(phase.generations+1)]
                generations = {}
                for g, directory in enumerate(dirs):
                    ev = inputs.optional(directory, "eval.json")
                    generations[str(g)] = {
                        "directory": str(directory.relative_to(inputs.repo)), "evaluation": ev,
                        "train": inputs.optional(directory, "train.json"),
                        "synth_stats": inputs.optional(directory, "synth_stats.json"),
                        "sampling": {lang: sampling_cell(inputs, directory, phase, lang) for lang in C.LANGS},
                    }
                cell = {"phase": phase_name, "arm": arm_name, "seed": run_seed,
                        "sw_share": arm.shares["sw"], "generations": generations, "languages": {}}
                ae = generations["1"]["evaluation"].get("data", {})
                g0 = generations["0"]["evaluation"].get("data", {})
                if phase_name.startswith(("p2share-", "p2seed-")):
                    ctrl_arm = next(C.ARMS[x] for x in phase.arms if C.ARMS[x].synthetic == "none")
                    rdir = gen_dir(volume, phase, ctrl_arm, run_seed, 1)
                    re = inputs.optional(rdir, "eval.json").get("data", {})
                    baseline = next(C.ARMS[x] for x in phase.arms if C.ARMS[x].synthetic == "all")
                    na = inputs.optional(gen_dir(volume, phase, baseline, run_seed, 1), "eval.json").get("data", {})
                else:
                    rdir, re, na = native_r_dir, native_r, native_a
                cell["control_directory"] = str(rdir.relative_to(inputs.repo))
                for li, lang in enumerate(C.LANGS):
                    rng_seed = int(np.random.SeedSequence([seed, li]).generate_state(1)[0])
                    try:
                        metrics = language_metrics(ae[lang], re.get(lang), na.get(lang), heldout, lang, n_boot, rng_seed)
                    except ERRORS as exc:
                        metrics = pending(f"gen-1 arm/control unavailable or invalid: {exc}")
                    metrics["positions"] = {}
                    for contrast, adir, refdir in (("gen0_level", dirs[0], dirs[0]),
                                                     ("A1_minus_R1", dirs[1], rdir),
                                                     ("A1_minus_gen0", dirs[1], dirs[0]),
                                                     ("R1_minus_gen0", rdir, dirs[0])):
                        try:
                            pa = inputs.load(adir, "eval_positions.json")
                            pr = inputs.load(refdir, "eval_positions.json")
                            metrics["positions"][contrast] = position_contrast(pa[lang], pr[lang], heldout, lang,
                                                                              n_boot=n_boot, seed=rng_seed)
                        except ERRORS as exc:
                            metrics["positions"][contrast] = pending(exc)
                    regressions = {}
                    for unit in UNITS_USED:
                        try:
                            try:
                                meta, _ = load_heldout(heldout, lang, np.asarray(ae[lang]["doc_n"]))
                            except ERRORS:
                                if unit != "nats/token":
                                    raise
                                meta = {}
                            rare = ae[lang].get("rare_word_rate")
                            npz_path = heldout / f"{lang}.npz"
                            if rare is None and npz_path.exists():
                                with np.load(npz_path, allow_pickle=False) as z:
                                    if "rare_word_rate" in z:
                                        rare = z["rare_word_rate"]
                                    elif "n_rare_words" in z and "n_words" in z:
                                        rare = z["n_rare_words"]/z["n_words"]
                            regressions[unit] = familiarity_regression(ae[lang], re[lang], g0[lang], meta, rare,
                                                                       unit=unit, n_boot=n_boot, seed=rng_seed)
                        except ERRORS as exc:
                            regressions[unit] = pending(exc)
                    metrics["familiarity"] = regressions
                    cell["languages"][lang] = metrics
                try:
                    cell["pooled_familiarity"] = pooled_familiarity(ae, re, g0, heldout,
                                                                    n_boot=n_boot, seed=seed)
                except ERRORS as exc:
                    cell["pooled_familiarity"] = pending(exc)
                cells[key] = cell
    bands = phase2_seed_band(cells, seed_band(inputs))
    curvature = {}
    g0dir = gen_dir(volume, native_phase, C.ARMS["P2_A"], 0, 0)
    for filename in inputs.curvature_paths(g0dir):
        curvature[filename] = {}
        for lang in C.LANGS:
            try:
                curvature[filename][lang] = curvature_association(inputs.load(g0dir, filename), native_a[lang], native_r[lang], lang,
                                                                  n_boot=n_boot, seed=seed)
            except ERRORS as exc:
                curvature[filename][lang] = pending(exc)
    h0, effects, shares = {}, {}, {}
    for lang in C.LANGS:
        if lang != "en":
            try:
                h0[lang] = independent_language_gap(native_a, native_r, heldout, lang, n_boot=n_boot, seed=seed)
            except ERRORS as exc:
                h0[lang] = pending(exc)
        effects[lang] = {}
        for arm_name in ("P2_CAP", "P2_B1E2", "P2_B4E2", "P2_B4E2_120M"):
            target = next(v for v in cells.values() if v["arm"] == arm_name and "-g2-" not in v["phase"])
            try:
                effect = target["languages"][lang]["subsets"]["tail"]["nats/token"]["vs_native_A"]
                band = bands["languages"][lang]["nats/token"]["band"]
                ci = effect["ci95"]
                effects[lang][arm_name] = {"status": "available", **effect, "seed_band": band,
                                          "beyond_seed_band": abs(effect["estimate"]) > band,
                                          "ci_entirely_beyond_band": ci[0] > band or ci[1] < -band}
            except ERRORS as exc:
                effects[lang][arm_name] = pending(exc)
        for b4name in ("P2_B4E2", "P2_B4E2_120M"):
            pair_key = f"{b4name}_minus_P2_B1E2"
            effects[lang][pair_key] = {}
            for unit in UNITS_USED:
                try:
                    b4cell = next(v for v in cells.values() if v["arm"] == b4name)
                    b1cell = next(v for v in cells.values() if v["arm"] == "P2_B1E2")
                    a4 = b4cell["generations"]["1"]["evaluation"]["data"][lang]
                    a1 = b1cell["generations"]["1"]["evaluation"]["data"][lang]
                    counts = {"n_targets": np.asarray(a4["doc_n"])}
                    if unit != "nats/token":
                        metadata, _ = load_heldout(heldout, lang, counts["n_targets"])
                        counts.update(metadata)
                    field, scale = UNITS[unit]
                    estimate = paired_summary(a4, a1, counts[field], a4["tail"], scale=scale,
                                              n_boot=n_boot, seed=seed)["erosion"]
                    band = bands["languages"][lang][unit]["band"]
                    ci = estimate["ci95"]
                    effects[lang][pair_key][unit] = {"status": "available", **estimate,
                        "seed_band": band, "beyond_seed_band": abs(estimate["estimate"]) > band,
                        "ci_entirely_beyond_band": ci[0] > band or ci[1] < -band}
                except ERRORS as exc:
                    effects[lang][pair_key][unit] = pending(exc)
        shares[lang] = {}
        for unit in UNITS_USED:
            rows = []
            for cell in cells.values():
                if not cell["phase"].startswith("p2share-") or C.ARMS[cell["arm"]].synthetic != "all":
                    continue
                metric = cell["languages"][lang].get("subsets", {}).get("tail", {}).get(unit, {})
                rows.append({"phase": cell["phase"], "share": cell["sw_share"], **metric.get("erosion", pending("arm or matched-share control pending"))})
            ready = [row for row in rows if "estimate" in row]
            shares[lang][unit] = {"points": rows, "fit": share_fit([row["share"] for row in ready], [row["estimate"] for row in ready])}
    # The plan singles out sw and hi_latn vs en; hi/bn are reported as unit controls.
    h0_values = [h0[l].get("gap_present") for l in ("sw", "hi_latn")]
    gap_present = True if any(v is True for v in h0_values) else (False if all(v is False for v in h0_values) else None)
    ef = [v.get("beyond_seed_band") if "minus_P2" not in name
          else v["nats/token"].get("beyond_seed_band")
          for row in effects.values() for name, v in row.items()]
    moved = True if any(v is True for v in ef) else (False if all(v is False for v in ef) else None)
    cv = [v.get("below_threshold") for langs in curvature.values() for v in langs.values()]
    # Never cherry-pick the most favorable curvature file. Any contradictory or
    # missing file/language leaves the aggregate unresolved, with all values saved.
    ranked = (not cv[0]) if cv and all(v is cv[0] and v is not None for v in cv) else None
    result = {"schema_version": 1, "post_hoc": True, "bootstrap": {"draws": n_boot, "seed": seed, "scope": "paired held-out documents, not training runs"},
              "cells": cells, "seed_band": bands, "h0": h0, "intervention_seed_band": effects,
              "curvature": curvature or pending("gen-0 curvature diagnostic not pulled"),
              "share_sweep": shares, "gate": gate_decision(gap_present, moved, ranked),
              "receipts": [{"path": row["path"], "metadata": {k: v for k, v in row["content"].items() if k != "files"},
                            "diagnostic_files": list(row["content"].get("files", {}))} for row in inputs.receipts],
              "warnings": inputs.warnings, "input_sha256": inputs.hashes}
    # Heldout helpers validate these arrays; include their bytes in provenance.
    for path in sorted([*heldout.glob("*.npz"), *heldout.glob("*.json")]):
        with path.open("rb") as handle:
            result["input_sha256"][str(path.relative_to(inputs.repo))] = hashlib.file_digest(handle, "sha256").hexdigest()
    return clean(result)


def scalar_fields(value, prefix=""):
    """Flatten nested scalar metadata, retaining every available ancillary metric."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from scalar_fields(item, f"{prefix}.{key}".strip("."))
    elif not isinstance(value, (list, tuple)):
        yield prefix, value


def fmt(value):
    if value is None:
        return "pending"
    if isinstance(value, dict):
        if "estimate" in value:
            ci = value.get("ci95")
            return f"{value['estimate']:.6g}" + (f" [{ci[0]:.6g}, {ci[1]:.6g}]" if ci else "")
        return "pending: " + value.get("reason", "not pulled")
    return f"{value:.6g}" if isinstance(value, float) else str(value).replace("|", "\\|").replace("\n", " ")


def markdown_report(result):
    lines = ["# Phase 2 incremental analysis", "", result["gate"]["plain_language"], "",
             f"Requested gate: **{result['gate']['verdict']}**. Original plan joint rule: **{result['gate']['original_plan_joint_verdict']}**.", "",
             "All findings are exploratory. CIs resample paired held-out documents, not training runs. Positive erosion means worse loss. Missing inputs are pending, never null findings.", "",
             result["gate"]["rule"], "", result["gate"]["identification"], "",
             "## Input coverage", "", "| Phase / arm / seed | Gen0 eval | Gen1 eval |", "|---|---|---|"]
    for key, cell in result["cells"].items():
        lines.append(f"| {key.replace('|', ' / ')} | {cell['generations']['0']['evaluation']['status']} | {cell['generations']['1']['evaluation']['status']} |")
    lines.extend(["", "## Gen-1 held-out loss and paired contrasts", "",
                  "Native gate arms use native R1; share sweeps use their own matching-share R1. Full means all held-out documents. Relative erosion is a fraction, identical in every unit. Intervention effects are arm minus native A1; share effects are versus their own A1.", "",
                  "| Cell | Language | Slice | Unit | NLL [95% CI] | R1 NLL [95% CI] | Erosion [95% CI] | Relative erosion [95% CI] | vs A1 [95% CI] |", "|---|---|---|---|---|---|---|---|---|"])
    for key, cell in result["cells"].items():
        for lang, metrics in cell["languages"].items():
            label = key.replace("|", " / ")
            if metrics["status"] == "pending":
                lines.append(f"| {label} | {lang} | tail/all | all | {fmt(metrics)} | pending | pending | pending | pending |")
            for subset, units in metrics.get("subsets", {}).items():
                for unit, v in units.items():
                    lines.append("| " + " | ".join([label, lang, subset, unit]+[fmt(v.get(k, v)) for k in ("level", "reference_level", "erosion", "relative_erosion", "vs_native_A")]) + " |")
    lines.extend(["", "## Gate diagnostics", "", result["seed_band"]["method"], "",
                  "The band compares gen-1 nats/token effects with the absolute historical seed difference; all three unit bands are retained in JSON. The point-band check and the stronger entire-CI-beyond-band check are both reported. No practical equivalence margin or multiplicity correction was specified.", "",
                  "| H0 contrast | Native byte erosion gap vs English [95% CI] | Gap present |", "|---|---|---|"])
    for lang, value in result["h0"].items():
        lines.append(f"| {lang} | {fmt(value)} | {value.get('gap_present', 'pending')} |")
    lines.extend(["", "H0 uses sw/hi_latn as the planned contrasts; hi/bn are unit controls. A CI overlapping zero leaves H0 pending: absence/equivalence needs a predeclared practical margin, which the plan does not supply.", "",
                  "| Language | Intervention | vs native A1 [95% CI] | Seed band | Point beyond band | Entire CI beyond band |", "|---|---|---|---|---|---|"])
    for lang, arms in result["intervention_seed_band"].items():
        for arm, value in arms.items():
            rows = value.items() if "minus_P2" in arm else [("nats/token", value)]
            for unit, item in rows:
                lines.append(f"| {lang} | {arm} ({unit}) | {fmt(item)} | {fmt(item.get('seed_band'))} | {item.get('beyond_seed_band', 'pending')} | {item.get('ci_entirely_beyond_band', 'pending')} |")
    lines.extend(["", "### Curvature", "", "Each file/subset is kept separate; no favorable-file selection or pooling across languages. A conflicting or incomplete set leaves the aggregate pending. Small pilots are exploratory and restricted-block traces do not measure whole-model curvature.", "",
                  "| Diagnostic | Language | Tail documents | Spearman | 95% document CI | Below 0.2 |", "|---|---|---|---|---|---|"])
    if result["curvature"].get("status") == "pending":
        lines.append(f"| {fmt(result['curvature'])} | all | pending | pending | pending | pending |")
    else:
        for name, langs in result["curvature"].items():
            for lang, v in langs.items():
                lines.append(f"| {name} | {lang} | {v.get('n', 'pending')} | {fmt(v.get('spearman'))} | {v.get('ci95', 'pending')} | {v.get('below_threshold', 'pending')} |")
    lines.extend(["", "## Position and EOS decomposition", "",
                  "Conditional losses use each component's targets. Additive contributions divide by whole-document targets/bytes/chars and sum to total erosion. EOS has zero text bytes, so standalone bits/EOS-byte is undefined. JSON retains bucket intersections, levels, head results and paired CIs in all allowed units.", "",
                  "| Cell | Language | Contrast | Slice | Component | Erosion nats/component-target [95% CI] | Contribution nats/all-target [95% CI] |", "|---|---|---|---|---|---|---|"])
    for key, cell in result["cells"].items():
        for lang, metrics in cell["languages"].items():
            for contrast, v in metrics["positions"].items():
                label = key.replace("|", " / ")
                if v["status"] == "pending":
                    lines.append(f"| {label} | {lang} | {contrast} | all | {fmt(v)} | pending | pending |")
                    continue
                for subset in ("tail", "all"):
                    for component, row in v["subsets"][subset]["paired_ci"].items():
                        lines.append(f"| {label} | {lang} | {contrast} | {subset} | {component} | {fmt(row['conditional_nats_per_target'].get('erosion'))} | {fmt(row['additive_contribution']['nats/token'].get('erosion'))} |")
                    check = v['subsets'][subset]['h_stop_descriptive']
                    lines.append(f"| {label} | {lang} | {contrast} | {subset} | H-stop descriptive | late exceeds earlier: {check['late_exceeds_all_earlier_buckets']} | EOS exceeds content: {check['eos_exceeds_content']} |")
    lines.extend(["", "## Sampling and training", "",
                  "Generation g samples train generation g+1; terminal generations need not sample. Lengths are retained loss tokens including retained EOS. Exact hazards use token IDs plus cap flags. Summary-only hazard bounds allow the final budget trim; decoded previews cannot recover exact stop IDs.", "",
                  "| Cell | Gen | Language | Capped fraction | Mean length | Median length | EOS rate | As-trained hazard | Corrected hazard |", "|---|---|---|---|---|---|---|---|---|"])
    for key, cell in result["cells"].items():
        for g, generation in cell["generations"].items():
            for lang, row in generation["sampling"].items():
                vals = [key.replace("|", " / "), g, lang]+[fmt(row.get(k, row.get(k+"_bounds"))) for k in
                        ("capped_fraction", "mean_length", "median_length", "eos_rate", "as_trained_stop_hazard", "censoring_corrected_stop_hazard")]
                lines.append("| " + " | ".join(vals) + " |")
    lines.extend(["", "### Training clocks", "", "| Cell | Gen | Steps | Train tokens (packed positions) | Language loss-token budgets | LR config | First loss | Final loss |", "|---|---|---|---|---|---|---|---|"])
    for key, cell in result["cells"].items():
        for g, generation in cell["generations"].items():
            data = generation["train"].get("data", {})
            train, cfg = data.get("train", {}), data.get("train_cfg", {})
            budget = {l: v.get("loss_tokens") for l, v in data.get("mix_counts", {}).items()}
            vals = [key.replace("|", " / "), g, train.get("steps"), train.get("train_tokens"), budget or None,
                    cfg.get("lr"), train.get("first_loss"), train.get("final_loss")]
            lines.append("| " + " | ".join(fmt(v) if not isinstance(v, dict) else str(v) for v in vals) + " |")
    lines.extend(["", "Full loss/lr curves, mix counts, init, config and timing are preserved in JSON. Packed train_tokens include context/masked positions and are not exact optimizer-used loss targets. Optimizer arms compared with native R estimate policy effects with an unmatched optimizer control.", "",
                  "## Share sweep", "", "Swahili share changes jointly in teacher and student; English compensates. Each point is A1-minus-matching-share-R1. Fits are unweighted descriptive isotonic versus flat SSE, with only 3–4 shares and no model-selection test.", "",
                  "| Language | Unit | Share | Erosion [95% CI] |", "|---|---|---|---|"])
    fit_lines = []
    for lang, units in result["share_sweep"].items():
        for unit, row in units.items():
            for point in row["points"]:
                lines.append(f"| {lang} | {unit} | {point['share']} | {fmt(point)} |")
            fit = row["fit"]
            fit_lines.append(f"{lang}/{unit} fit: " + (f"best={fit['best_monotone']}, SSE={fit['sse']}, rho={fit['spearman']} (exploratory)." if fit["status"] == "available" else fmt(fit)))
    lines.extend(["", *[line+"\n" for line in fit_lines]])
    lines.extend(["", "## Familiarity covariates", "", "Within-language equal-document OLS of per-document gen-1 erosion on gen-0 bits/byte, length, tail and rare-word rate if available. Bootstrap refits are stratified by tail. Rare-word rates are never replaced by a binary tail flag. Nonidentifiable coefficients are null. This is descriptive association, not a causal familiarity estimate.", "",
                  "| Cell | Language | Outcome unit | Covariate | Coefficient [95% CI] |", "|---|---|---|---|---|"])
    for key, cell in result["cells"].items():
        for lang, row in cell["languages"].items():
            for unit, fit in row["familiarity"].items():
                if fit["status"] == "pending":
                    lines.append(f"| {key.replace('|', ' / ')} | {lang} | {unit} | pending | {fmt(fit)} |")
                else:
                    for cov, value in fit["coefficients"].items():
                        lines.append(f"| {key.replace('|', ' / ')} | {lang} | {unit} | {cov} | {fmt(value) if value['estimate'] is not None else 'unidentified'} |")
                    if fit["rare_word_rate"]["status"] == "pending":
                        lines.append(f"| {key.replace('|', ' / ')} | {lang} | {unit} | rare_word_rate | {fmt(fit['rare_word_rate'])} |")
    lines.extend(["", "### Pooled language-fixed-effect byte sensitivity", "",
                  "This Phase-1-style sensitivity uses aligned languages with gen0, R1 and byte counts. The first available language is the reference; absent languages are excluded explicitly. Bootstrap strata preserve language and tail membership.", "",
                  "| Cell | Included languages | Covariate | Coefficient [95% CI] |", "|---|---|---|---|"])
    for key, cell in result["cells"].items():
        fit = cell["pooled_familiarity"]
        if fit["status"] == "pending":
            lines.append(f"| {key.replace('|', ' / ')} | pending | pending | {fmt(fit)} |")
        else:
            for cov, value in fit["coefficients"].items():
                lines.append(f"| {key.replace('|', ' / ')} | {', '.join(fit['languages'])} | {cov} | {fmt(value) if value['estimate'] is not None else 'unidentified'} |")
    lines.extend(["", "## Ancillary eval and synthetic-text metrics", "", "All scalar fields from eval.json/synth_stats.json are tabulated, including distinct-n, Zipf, rare survival, script fraction and Belebele when present. Historical nonfinite values become JSON null. Per-document arrays remain in analysis.json.", "",
                  "| Cell | Gen | Source | Field | Value |", "|---|---|---|---|---|"])
    for key, cell in result["cells"].items():
        for g, generation in cell["generations"].items():
            for name in ("evaluation", "synth_stats"):
                payload = generation[name]
                for field, value in scalar_fields(payload.get("data", {"pending": payload.get("reason")})):
                    lines.append(f"| {key.replace('|', ' / ')} | {g} | {name} | {field} | {fmt(value)} |")
    lines.extend(["", "## Reproduction and provenance", "", "Run `.venv/bin/python scripts/phase2_analyze.py`. Inputs are read-only. `analysis.json` records every read JSON/NPZ SHA-256, launch receipt, bootstrap setting, missing-input reason and full diagnostics. Repeated invocations replace only the derived analysis outputs. Figures are PNG/PDF; pending figures have explicit placeholders.", ""])
    return "\n".join(lines)


def write_figures(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    files = []
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            path = output / f"{name}.{ext}"
            fig.savefig(path, dpi=180, metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None)
            files.append(path.name)
        plt.close(fig)
    def finish(ax, used, ylabel):
        ax.set_ylabel(ylabel)
        ax.axhline(0, color="gray", lw=.5)
        if not used:
            ax.text(.5, .5, "Pending result pulls", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.legend(fontsize=6)
    def ci_point(ax, x, metric, **kwargs):
        y, ci = metric["estimate"], metric["ci95"]
        ax.errorbar(x, y, yerr=[[max(0, y-ci[0])], [max(0, ci[1]-y)]], capsize=2, **kwargs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, unit in zip(axes, UNITS_USED):
        used = False
        arms = [v for v in result["cells"].values()
                if v["phase"].startswith("p2gate-") and "-g2-" not in v["phase"]]
        for ai, cell in enumerate(arms):
            for j, lang in enumerate(C.LANGS):
                metric = cell["languages"][lang].get("subsets", {}).get("tail", {}).get(unit, {}).get("erosion")
                if metric and "estimate" in metric:
                    ci_point(ax, j+(ai-(len(arms)-1)/2)*.08, metric, fmt="o", color=f"C{ai}", label=cell["arm"] if j == 0 else None, alpha=.8)
                    used = True
        ax.set_xticks(range(5), C.LANGS, rotation=25)
        finish(ax, used, f"Tail erosion ({unit})")
    save(fig, "gate_erosion")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, unit in zip(axes, UNITS_USED):
        used = False
        for lang, units in result["share_sweep"].items():
            ready = sorted([p for p in units[unit]["points"] if "estimate" in p], key=lambda p: p["share"])
            if ready:
                line, = ax.plot([p["share"] for p in ready], [p["estimate"] for p in ready], label=lang)
                for point in ready:
                    ci_point(ax, point["share"], point, fmt="o", color=line.get_color())
                fit = units[unit]["fit"]
                if fit["status"] == "available":
                    ax.plot(fit["shares"], fit["fitted"][fit["best_monotone"]], ls="--", color=line.get_color(), alpha=.6)
                    ax.plot(fit["shares"], fit["fitted"]["flat"], ls=":", color=line.get_color(), alpha=.5)
                used = True
        ax.set_xlabel("Swahili training share")
        finish(ax, used, f"Tail erosion ({unit})")
    save(fig, "share_sweep")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, field in zip(axes, ("capped_fraction", "as_trained_stop_hazard", "censoring_corrected_stop_hazard")):
        used = False
        for cell in result["cells"].values():
            if cell["arm"] not in ("P2_A", "P2_CAP", "P2_Q0G", "P2_QG0"):
                continue
            for lang in C.LANGS:
                points = [(int(g), row["sampling"][lang].get(field)) for g, row in cell["generations"].items()]
                points = [(g, y) for g, y in points if y is not None]
                if points:
                    ax.plot(*zip(*points), "o-", label=f"{cell['phase']}/{lang}", alpha=.6)
                    used = True
        ax.set_xlabel("Sampling generation (feeds next generation)")
        finish(ax, used, field.replace("_", " "))
    save(fig, "sampling")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    used = [False, False]
    for cell in result["cells"].values():
        for g, row in cell["generations"].items():
            train = row["train"].get("data", {}).get("train", {})
            for j, field in enumerate(("loss_curve", "lr_curve")):
                curve = train.get(field, [])
                if curve:
                    axes[j].plot(np.arange(1, len(curve)+1), curve, label=f"{cell['arm']}/g{g}", alpha=.7)
                    used[j] = True
    for j, label in enumerate(("Training loss", "Learning rate")):
        axes[j].set_xlabel("Optimizer step")
        finish(axes[j], used[j], label)
    save(fig, "training")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    native = result["cells"]["p2gate-native-v1|P2_A|s0"]
    used = [False, False]
    for lang, metrics in native["languages"].items():
        pos = metrics["positions"]["A1_minus_R1"]
        if pos["status"] != "available":
            continue
        subset = pos["subsets"]["tail"]
        bucket_values = [b["total"]["erosion_nats_per_target"] for b in subset["positions"]]
        axes[0].plot(range(len(bucket_values)), bucket_values, "o-", label=lang)
        axes[0].set_xticks(range(len(bucket_values)), [f"{b['targets'][0]}–{b['targets'][1]}" for b in subset["positions"]], rotation=25)
        for j, component in enumerate(("content", "eos")):
            metric = subset["paired_ci"][component]["conditional_nats_per_target"].get("erosion")
            if metric:
                ci_point(axes[1], j, metric, fmt="o", label=lang if j == 0 else None)
        used = [True, True]
    axes[1].set_xticks([0, 1], ["Content", "EOS"])
    for ax, have in zip(axes, used):
        finish(ax, have, "Native A1−R1 tail erosion (nats/target)")
    save(fig, "positions_eos")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT, help="repository root (also supports fixture checkouts)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args(argv)
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")
    result = build_analysis(args.repo, n_boot=args.n_boot, seed=args.seed)
    output = args.repo / "runs/analysis/phase2"
    output.mkdir(parents=True, exist_ok=True)
    result["figures"] = write_figures(result, output)
    (output / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    (output / "report.md").write_text(markdown_report(result))
    (output / "gate_verdict.json").write_text(json.dumps(result["gate"], indent=2, allow_nan=False)+"\n")
    print(f"Wrote {output}: {len(result['cells'])} configured cells; gate={result['gate']['verdict']}")


if __name__ == "__main__":
    main()
