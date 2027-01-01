"""Post-hoc position/EOS erosion from enriched eval.json files, entirely offline.

Positive erosion means arm NLL exceeds the supplied reference. Supply a real-only
control from the same generation and seed, or gen 0 for an unadjusted comparison.
This module never loads models or datasets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def validate_language(record: dict) -> dict:
    """Validate schema and additive identities before comparing held-out rows."""
    if "position_metrics" not in record:
        raise ValueError("missing position_metrics: re-evaluate with position_metrics=True")
    metrics = record["position_metrics"]
    if metrics.get("version") != 1:
        raise ValueError("unsupported position_metrics version")
    buckets = metrics["buckets"]
    next_position = 1
    if not buckets:
        raise ValueError("buckets must be nonempty")
    for bounds in buckets:
        if (len(bounds) != 2 or any(type(i) is not int for i in bounds)
                or bounds[0] != next_position or bounds[1] < bounds[0]):
            raise ValueError("buckets must be contiguous inclusive target positions starting at 1")
        next_position = bounds[1] + 1
    eos_ids = metrics["eos_token_ids"]
    if not eos_ids or any(type(i) is not int or i < 0 for i in eos_ids) or len(set(eos_ids)) != len(eos_ids):
        raise ValueError("eos_token_ids must be a nonempty set of nonnegative integers")
    if any(type(t) is not bool for t in record["tail"]):
        raise ValueError("tail must contain boolean flags")
    size, width = len(record["doc_n"]), len(buckets)
    out = {"buckets": buckets, "eos_token_ids": sorted(eos_ids),
           "tail": np.asarray(record["tail"], dtype=bool)}
    if out["tail"].shape != (size,):
        raise ValueError("tail must have one flag per document")
    for key in ("doc_sum", "doc_n", "doc_bucket_sum", "doc_bucket_n", "doc_bucket_eos_sum",
                "doc_bucket_eos_n", "doc_content_sum", "doc_content_n", "doc_eos_sum", "doc_eos_n"):
        values = np.asarray(record[key] if key in ("doc_sum", "doc_n") else metrics[key], dtype=float)
        shape = (size, width) if "bucket" in key else (size,)
        if values.shape != shape or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"{key} must have shape {shape} and finite nonnegative values")
        if key.endswith("_n") and np.any(values != np.floor(values)):
            raise ValueError(f"{key} must contain integer counts")
        out[key] = values

    def equal(left, right, message):
        if not np.allclose(left, right, rtol=1e-6, atol=1e-5):
            raise ValueError(message)

    for prefix in ("doc", "doc_bucket", "doc_bucket_eos", "doc_content", "doc_eos"):
        if np.any((out[f"{prefix}_n"] == 0) & (out[f"{prefix}_sum"] != 0)):
            raise ValueError(f"{prefix} has nonzero loss for zero targets")
    equal(out["doc_bucket_n"].sum(1), out["doc_n"], "bucket counts do not sum to doc_n")
    equal(out["doc_bucket_sum"].sum(1), out["doc_sum"], "bucket losses do not sum to doc_sum")
    equal(out["doc_content_n"] + out["doc_eos_n"], out["doc_n"], "content/EOS counts do not sum to doc_n")
    equal(out["doc_content_sum"] + out["doc_eos_sum"], out["doc_sum"], "content/EOS losses do not sum to doc_sum")
    equal(out["doc_bucket_eos_n"].sum(1), out["doc_eos_n"], "bucket EOS counts do not sum to doc_eos_n")
    equal(out["doc_bucket_eos_sum"].sum(1), out["doc_eos_sum"], "bucket EOS losses do not sum to doc_eos_sum")
    if np.any(out["doc_bucket_eos_n"] > out["doc_bucket_n"]):
        raise ValueError("EOS counts exceed bucket target counts")
    if np.any(out["doc_bucket_eos_sum"] > out["doc_bucket_sum"] + 1e-5):
        raise ValueError("EOS losses exceed bucket losses")
    capacity = np.array([hi - lo + 1 for lo, hi in buckets])
    starts = np.array([lo for lo, hi in buckets])
    expected_counts = np.clip(out["doc_n"][:, None] - starts + 1, 0, capacity)
    equal(out["doc_bucket_n"], expected_counts, "bucket counts disagree with target positions")
    return out


def compare_evals(arm: dict, reference: dict) -> dict:
    """Token-weighted arm-minus-reference erosion on paired tail/head/all docs.

    Each component has its own per-target erosion and an additive contribution
    normalized by *all* targets in that slice. Empty denominators produce None.
    Pairing checks counts and tail membership; callers must ensure document
    identities, model, seed, and generation are appropriate for their contrast.
    """
    if not arm or arm.keys() != reference.keys():
        raise ValueError("evals must contain the same nonempty language set")
    languages = {}
    for lang in arm:
        a, r = validate_language(arm[lang]), validate_language(reference[lang])
        if a["buckets"] != r["buckets"] or a["eos_token_ids"] != r["eos_token_ids"]:
            raise ValueError(f"{lang}: bucket definitions or EOS IDs differ")
        for key in ("doc_n", "tail", "doc_bucket_n", "doc_bucket_eos_n", "doc_content_n", "doc_eos_n"):
            if not np.array_equal(a[key], r[key]):
                raise ValueError(f"{lang}: paired documents disagree on {key}")
        slices = {}
        for name, mask in (("tail", a["tail"]), ("head", ~a["tail"]),
                           ("all", np.ones(len(a["tail"]), dtype=bool))):
            all_n = int(a["doc_n"][mask].sum())

            def component(a_sum, r_sum, counts):
                n = int(counts[mask].sum())
                a_loss, r_loss = float(a_sum[mask].sum()), float(r_sum[mask].sum())
                return {"n_targets": n, "arm_sum": a_loss, "reference_sum": r_loss,
                        "arm_nll": a_loss / n if n else None,
                        "reference_nll": r_loss / n if n else None,
                        "erosion_nats_per_target": (a_loss - r_loss) / n if n else None,
                        "contribution_nats_per_all_targets": (a_loss - r_loss) / all_n if all_n else None}

            result = {"n_docs": int(mask.sum()),
                      "total": component(a["doc_sum"], r["doc_sum"], a["doc_n"])}
            for label in ("content", "eos"):
                prefix = f"doc_{label}"
                result[label] = component(a[f"{prefix}_sum"], r[f"{prefix}_sum"], a[f"{prefix}_n"])
            positions = []
            for i, bounds in enumerate(a["buckets"]):
                a_sum, r_sum = a["doc_bucket_sum"][:, i], r["doc_bucket_sum"][:, i]
                counts = a["doc_bucket_n"][:, i]
                a_eos, r_eos = a["doc_bucket_eos_sum"][:, i], r["doc_bucket_eos_sum"][:, i]
                eos_n = a["doc_bucket_eos_n"][:, i]
                positions.append({"targets": bounds, "total": component(a_sum, r_sum, counts),
                                  "content": component(np.maximum(0, a_sum - a_eos),
                                                       np.maximum(0, r_sum - r_eos), counts - eos_n),
                                  "eos": component(a_eos, r_eos, eos_n)})
            result["positions"] = positions
            slices[name] = result
        languages[lang] = slices
    return {"version": 1, "units": "nats", "contrast": "arm minus reference", "languages": languages}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", type=Path, required=True, help="enriched eval.json for the arm checkpoint")
    parser.add_argument("--reference", type=Path, required=True, help="enriched control or gen-0 eval.json")
    parser.add_argument("--reference-kind", choices=("control", "gen0"), default="control",
                        help="label the supplied reference; does not infer a seed or select files")
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args(argv)
    try:
        if args.output and args.output.resolve() in (args.arm.resolve(), args.reference.resolve()):
            raise ValueError("output must not overwrite either input eval file")
        result = compare_evals(json.loads(args.arm.read_text()), json.loads(args.reference.read_text()))
        result["reference_kind"] = args.reference_kind
        result["sources"] = {"arm": str(args.arm.resolve()), "reference": str(args.reference.resolve())}
        serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized)
        else:
            print(serialized, end="")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
