"""Offline regression tests for the family port and matched real control."""

import hashlib
import json

import numpy as np
import pytest

from collapse import chain, config as C, data, mix
from scripts.prepare_qwen import retokenize
from tests.fakes import CharTokenizer, fake_texts


def manifest(texts, indices, flags):
    return {
        "stream_index": np.array(indices),
        "tail": np.array(flags),
        "text_sha1": np.array([hashlib.sha1(t.encode()).hexdigest() for t in texts]),
    }


def test_fixed_membership_and_window(tmp_path):
    tok = CharTokenizer()
    tok.bos_token_id = None
    texts = ["abc", "z" * 1022, "x" * 1023]
    reference = manifest(texts, [1, 3, 4], [False, True, False])
    stream = iter(["skipped", texts[0], "skipped", *texts[1:], *fake_texts(5)])
    docs, units = retokenize(stream, reference, tok)
    assert [len(doc) for doc in docs] == [5, 1024, 1024]
    assert units["n_bytes"].tolist() == [3, 1022, 1023]
    assert units["truncated"].tolist() == [False, False, True]
    assert all(doc[0] == tok.eos_token_id for doc in docs)
    summary = data.prepare_language(
        "en",
        tmp_path,
        tok,
        stream=stream,
        heldout_docs=3,
        fixed_heldout=(docs, units["tail"]),
        pool_tokens=1,
        prefix_docs=1,
    )
    assert summary["train_docs"] == 1
    flat, off = data.read_docs(tmp_path / "data/en/heldout")
    np.testing.assert_array_equal(flat, np.concatenate(docs))
    np.testing.assert_array_equal(np.diff(off) - 1, units["n_targets"])
    np.testing.assert_array_equal(np.load(tmp_path / "data/en/heldout_tail.npy"), reference["tail"])
    with pytest.raises(ValueError, match="hash mismatch"):
        retokenize(iter(["skip", "wrong"]), reference, tok)


@pytest.mark.parametrize("native_recipe", [False, True])
def test_matched_real_enters_gen1_without_teacher(tmp_path, monkeypatch, native_recipe):
    phase = C.PHASES[C.MATCHED_REAL]
    assert phase.arms == ("P2_R",) and phase.seeds == (0,) and phase.tokens_per_gen == 30_000_000
    assert phase.train == C.PHASES["p2gate-b4eta2-fixed30m-v1"].train
    assert C.ARMS[phase.arms[0]].real_slice_policy == "legacy"

    def build(root, arm, g, budget, lineage, rng):
        assert root == tmp_path and arm == C.ARMS["P2_R"] and g == 1 and not lineage
        return {l: [(np.array([1, 3, 2]), 0)] for l in C.LANGS}

    monkeypatch.setattr(mix, "build", build)
    native = chain.gen_dir(tmp_path, C.PHASES["p2gate-native-v1"], C.ARMS["P2_R"], 0, 1)
    native.mkdir(parents=True)
    (native / "train.json").write_text(json.dumps({"mix_counts": {}}))
    with pytest.raises(ValueError, match="input counts"):
        chain.run_cell(
            tmp_path,
            C.MATCHED_REAL,
            "P2_R",
            0,
            device="cpu",
            native_recipe=native_recipe,
            load_tok=lambda _: CharTokenizer(),
            load_model=lambda _: pytest.fail("preflight must precede training"),
        )
    path = tmp_path / "runs" / phase.name
    if native_recipe:
        path /= "native"
    assert (path / phase.model / "P2_R-s0/gen1").is_dir()
    assert not (path / phase.model / "gen0-default-s0").exists()
    assert not chain.langs_to_sample(phase, C.ARMS["P2_R"], 1)


def test_qwen_requires_prepared_family_namespace(tmp_path):
    phase = C.PHASES[C.QWEN_PHASE]
    assert phase.seeds == (0, 1) and phase.generations == 2
    assert chain.langs_to_sample(phase, C.ARMS["A"], 0) == C.LANGS
    assert not chain.langs_to_sample(phase, C.ARMS["R"], 1)
    with pytest.raises(FileNotFoundError, match="families/qwen2.5-1.5b"):
        chain.run_cell(tmp_path, C.QWEN_PHASE, "A", 0, device="cpu", load_tok=lambda _: CharTokenizer())


@pytest.mark.parametrize("scale,status", [(1, "supported"), (0, "indeterminate"), (5, "unmet")])
def test_prospective_replication_uses_both_seeds_and_generation_ratios(tmp_path, monkeypatch, scale, status):
    import acl_endpoints

    p = C.PHASES[C.QWEN_PHASE]
    monkeypatch.setattr(acl_endpoints, "META", tmp_path)
    hashes = ["x", "y", "z"]
    tail = [True, False, True]
    units = {
        "text_sha1": hashes,
        "stream_index": [0, 1, 2],
        "tail": tail,
        "n_targets": [2, 2, 2],
        "n_bytes": [8, 8, 8], "truncated": [False, False, True],
        "ends_with_eos": [True, True, True], "shared_tail_bytes": [8, 8],
    }
    for lang in C.LANGS:
        np.savez(tmp_path / f"{lang}.npz", **units)
    for seed in p.seeds:
        for g in (0, 1, 2):
            for arm in (p.arms if g else ("shared",)):
                records = {}
                for lang in C.LANGS:
                    delta = ((1 + seed) * scale if lang == "en" else 4) * g
                    nll = 10 + (delta if arm == "A" else 0)
                    records[lang] = {
                        "doc_sum": [nll] * 3, "shared_tail_sum": [nll] * 2,
                        "doc_n": units["n_targets"],
                        "tail": tail,
                        "heldout_units": units,
                    }
                d = tmp_path / p.run_name / p.model / f"{arm}-s{seed}" / f"gen{g}"
                if not g:
                    d = tmp_path / p.run_name / p.model / f"gen0-default-s{seed}"
                d.mkdir(parents=True)
                (d / "done.json").write_text("{}")
                (d / "eval.json").write_text(json.dumps(records))
    monkeypatch.setattr(acl_endpoints, "SERIES", {f"1.5B|s{s}": (tmp_path / p.run_name / p.model, s)
                                                 for s in p.seeds})
    result = acl_endpoints.family(tmp_path)
    assert result["sensitivity"]["jointly_complete"]["paired_family_comparison"][1]["sw"][
        "qwen_minus_apertus_bpb"]["ci"] == [0.0, 0.0]
    assert result["status"] == status
    if status != "supported":
        assert result["all_four_pass"] is (None if status == "indeterminate" else False)
        return
    assert result["sensitivity"]["jointly_complete"]["tail_counts"]["sw"] == 1
    assert result["sensitivity"]["shared_window"]["all_four_pass"]
    assert result["all_four_pass"]
    for g in (1, 2):
        assert result["generations"][g]["pooled"]["multiple"]["sw"]["estimate"] == pytest.approx(4 / 1.5)
    assert result["g1_share_of_g2_gap"]["sw"] == pytest.approx(0.5)


def test_snapshot_refuses_candidate_and_changed_mount(tmp_path):
    from collapse import acl_snapshot as snap
    phase = C.MATCHED_REAL
    hashes = {}
    for rel in snap.inputs(phase):
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"fake")
        hashes[str(rel)] = snap.sha(path)
    manifest = {"phase": phase, "version": 1, "files": hashes}
    with pytest.raises(ValueError, match="historical"):
        snap.verify_files(tmp_path, phase, manifest)
    manifest["historical_authentication"] = "independent-original-slice-digests"
    snap.verify_files(tmp_path, phase, manifest)
    snap.bind_run(tmp_path, phase, manifest)
    (tmp_path / "data/en/train.bin").write_bytes(b"same length is insufficient")
    with pytest.raises(ValueError, match="train.bin"):
        snap.verify_files(tmp_path, phase, manifest)
    with pytest.raises(ValueError, match="different"):
        snap.bind_run(tmp_path, phase, {**manifest, "files": {}}, create=False)


def test_incomplete_evaluations_inventory_shared_gen0(tmp_path):
    from acl_endpoints import family, matched
    result = family(tmp_path)
    assert result["all_four_pass"] is None and result["status"] == "incomplete"
    assert len(result["inventory"]) == 10 and "gen0-default-s1" in result["inventory"]
    assert matched(tmp_path)["status"] == "incomplete"


def test_amended_pair_requires_literal_frozen_replay():
    from pathlib import Path
    from collapse import acl_snapshot as snap

    root = Path(__file__).resolve().parents[1]
    original = json.loads((root / "results/audit/acl/r30-replay.candidate.json").read_text())
    bundle = {**original, "version": 2,
              "base": {str(snap.APERTUS_BASE / k): "0"*64 for k in snap.APERTUS_FILES}}
    bundle["base"][str(snap.APERTUS_BASE / "model.safetensors")] = (
        "65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b")
    snap.validate_manifest(C.MATCHED_REAL, bundle)
    bundle["slices"]["en"]["ordered_slice_sha256"] = "c"*64
    with pytest.raises(ValueError, match="approved pair"):
        snap.validate_manifest(C.MATCHED_REAL, bundle)
