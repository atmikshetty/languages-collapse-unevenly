"""Integrity and data minimization checks for the files distributed with the paper."""

import hashlib
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_heldout_files_match_public_checksums():
    files = sorted((RESULTS / "heldout").glob("*.npz"))
    assert len(files) == 5
    for path in files:
        metadata = json.loads(path.with_suffix(".meta.json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["npz_sha256"]
        with np.load(path) as arrays:
            assert {"token_ids", "token_offsets"}.isdisjoint(arrays.files)
            assert len(arrays["tail"]) == 1000 and arrays["tail"].sum() == 100


def test_belebele_audit_records_conflicts_without_passage_text():
    audit = json.loads((RESULTS / "audit/phase1/belebele.json").read_text())
    rows = [row for data in audit["reconstruction"]["languages"].values()
            for row in data["conflicting_duplicate_rows"]]
    assert len(rows) == 13
    for row in rows:
        assert "selected_text" not in row and "discarded_text" not in row
        assert row["selected_text_sha256"] != row["discarded_text_sha256"]
        for key in ("selected_text_sha256", "discarded_text_sha256"):
            assert len(bytes.fromhex(row[key])) == 32


def test_all_evaluations_preserve_document_alignment_and_summaries():
    reference = {}
    for path in (RESULTS / "heldout").glob("*.npz"):
        with np.load(path) as arrays:
            reference[path.stem] = dict(arrays)
    files = sorted((RESULTS / "runs").rglob("eval.json"))
    assert len(files) == 191 + 8  # Includes shared baselines and reused trajectories.
    for path in files:
        records = json.loads(path.read_text())
        assert records.keys() == reference.keys(), path
        for lang, row in records.items():
            fixed = reference[lang]
            units = row.get("heldout_units", fixed)
            mask = np.array(row["tail"], dtype=bool)
            n = np.array(row["doc_n"])
            sums = np.array(row["doc_sum"])
            assert np.array_equal(mask, fixed["tail"]), (path, lang)
            assert np.array_equal(units["text_sha1"], fixed["text_sha1"]), (path, lang)
            assert np.array_equal(n, units["n_targets"]), (path, lang)
            assert np.all(n > 0) and np.all(np.isfinite(sums)), (path, lang)
            np.testing.assert_allclose(row["doc_nll"], sums / n)
            for field, idx in (("nll", slice(None)), ("nll_tail", mask), ("nll_head", ~mask)):
                np.testing.assert_allclose(row[field], sums[idx].sum() / n[idx].sum(),
                                           err_msg=f"{path} {lang} {field}")


def test_seed_decisions_follow_the_registered_compute_limit():
    """Each addendum ran the largest design whose projected compute stayed within its registered limit."""
    acl = RESULTS / "audit/acl"
    load = lambda pattern: json.loads(next(acl.glob(pattern)).read_text())
    assert not load("exposure/seed1-refused-*.json")["allowed"]
    assert load("exposure/seed1-refused-*.json")["projected_total_share"] > 1
    assert load("exposure_h/admission.json")["projected_total_share"] <= 1
    assert load("exposure_h/item4.json")["projected_total_share"] <= 1
    for study, seeds in (("qwen05", [0, 1, 2]), ("qwen3b", [0])):
        plan = load(f"{study}/seed-plan-*.json")
        assert plan["admitted"] == seeds and plan["projected_total_share"] <= 1
    assert load("qwen3b/seed-plan-*.json")["projected_total_share_with_one_more_seed"] > 1
    long = load("qwen05long/seed-plan-*.json")
    assert long["admitted"] == [0, 1] and long["projected_total_share_with_seed2"] > 1
    k = load("seeds_k/admission.json")
    assert k["k2_total_share"] <= 1 and k["k1_total_share"] <= 1


def test_qwen_replay_hashes():
    # The execution gate checked ten files by content. The archived hashes also
    # allow a retrospective comparison of all 61 data files across these snapshots.
    def files(name):
        snapshot = json.loads((RESULTS / "audit/acl" / name).read_text())
        return {key.split("/data/")[1]: value for key, value in snapshot["files"].items() if "/data/" in key}

    original = files("acl-qwen-v1.snapshot.json")
    assert len(original) == 61
    for name in ("acl-qwen05-v1.snapshot.json", "acl-qwen3b-v1.snapshot.json",
                 "acl-seeds-k-v1.qwen3b.snapshot.json"):
        assert files(name) == original
