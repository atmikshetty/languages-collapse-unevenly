import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from collapse import config as C
from collapse import data, evaluate
from tests.fakes import CharTokenizer, fake_texts, tiny_model
from scripts import phase2_positions


@torch.no_grad()
def _legacy_doc_nll(model, docs, device, batch=16):
    """Frozen pre-diagnostic scorer: protects reduction and JSON float bytes."""
    order = np.argsort([-len(d) for d in docs])
    res = {}
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        length = max(len(docs[j]) for j in idx)
        x = torch.zeros(len(idx), length, dtype=torch.long)
        mask = torch.zeros_like(x)
        for row, j in enumerate(idx):
            d = torch.as_tensor(np.asarray(docs[j], dtype=np.int64))
            x[row, :len(d)] = d
            mask[row, :len(d)] = 1
        x, mask = x.to(device), mask.to(device)
        targets = x[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            h = evaluate.hidden_states(model, x, mask)
            nll = evaluate.token_nll(model, h[:, :-1], targets, grad=False)
        for row, j in enumerate(idx):
            res[int(j)] = (float(nll[row].sum()), int(mask[row, 1:].sum()))
    return [res[j] for j in range(len(docs))]


def test_doc_nll_matches_manual():
    torch.manual_seed(0)
    model = tiny_model().eval()
    docs = [np.array([1, 5, 6, 7, 2]), np.array([1, 9, 2])]
    pairs = evaluate.doc_nll(model, docs, "cpu", batch=2)
    with torch.no_grad():
        x = torch.tensor([docs[1]])
        lp = torch.log_softmax(model(input_ids=x).logits[0, :-1], -1)
        manual = -lp[torch.arange(2), x[0, 1:]].sum()
    assert pairs[1][1] == 2
    assert abs(pairs[1][0] - float(manual)) < 1e-4


def test_position_record_boundaries():
    targets = np.full(1024, 9)
    targets[[31, 32, 127, 128, 255, 256, 544, 545, 1023]] = 2
    losses = np.arange(1, 1025, dtype=np.float32)
    record = evaluate._position_record(losses, targets, (2,))
    assert record["bucket_n"] == [32, 96, 128, 289, 479]
    assert record["bucket_eos_n"] == [1, 2, 2, 2, 2]
    assert sum(record["bucket_sum"]) == float(losses.sum())
    assert record["eos_sum"] == float(losses[targets == 2].sum())
    assert record["content_sum"] + record["eos_sum"] == float(losses.sum())


def test_position_eos_id_set():
    model = tiny_model()
    model.config.eos_token_id = [2, 7, 2]
    assert evaluate._eos_ids(model) == (2, 7)
    assert evaluate._eos_ids(model, 3) == (3,)
    with pytest.raises(ValueError, match="EOS token IDs"):
        evaluate._eos_ids(model, [])


def test_position_scores_reuse_fake_model_losses():
    torch.manual_seed(8)
    model = tiny_model().eval()
    docs = [np.array([1, 9, 2]), np.array([1] + [9] * 546),
            np.array([1, 2, 9, 7, 2]), np.array([1, 9])]
    pairs, records = evaluate._doc_nll(model, docs, "cpu", batch=2, eos_ids=(2, 7))
    assert pairs == _legacy_doc_nll(model, docs, "cpu", batch=2)
    assert records[1]["bucket_n"] == [32, 96, 128, 289, 1]
    for doc, (total, count), record in zip(docs, pairs, records):
        assert sum(record["bucket_n"]) == count
        assert sum(record["bucket_sum"]) == pytest.approx(total, rel=1e-6)
        assert record["content_sum"] + record["eos_sum"] == pytest.approx(total, rel=1e-6)
        with torch.no_grad():
            x = torch.tensor(doc).unsqueeze(0)
            losses = -model(x).logits[0, :-1].log_softmax(-1)[torch.arange(count), x[0, 1:]]
        mask = np.isin(doc[1:], [2, 7])
        assert record["eos_n"] == int(mask.sum())
        assert record["eos_sum"] == pytest.approx(float(losses[torch.tensor(mask)].sum()), abs=1e-5)
    # Truncated content-only documents and right padding contribute no fake EOS.
    assert records[1]["eos_sum"] == records[3]["eos_sum"] == 0
    with pytest.raises(ValueError, match="1-1024 targets"):
        evaluate._doc_nll(model, [np.ones(1026, dtype=int)], "cpu", eos_ids=(2,))


def _position_fixture(content_nll=2.0, eos_nll=5.0):
    counts = np.array([[32, 8, 0, 0, 0], [32, 96, 128, 289, 5]])
    stops = np.array([[0, 1, 0, 0, 0], [0, 0, 0, 0, 1]])
    bucket_loss = (counts - stops) * content_nll + stops * eos_nll
    metrics = {
        "version": 1, "buckets": [list(b) for b in evaluate.POSITION_BUCKETS], "eos_token_ids": [2],
        "doc_bucket_sum": bucket_loss.tolist(), "doc_bucket_n": counts.tolist(),
        "doc_bucket_eos_sum": (stops * eos_nll).tolist(), "doc_bucket_eos_n": stops.tolist(),
        "doc_content_sum": ((counts - stops).sum(1) * content_nll).tolist(),
        "doc_content_n": (counts - stops).sum(1).tolist(),
        "doc_eos_sum": (stops.sum(1) * eos_nll).tolist(), "doc_eos_n": stops.sum(1).tolist(),
    }
    return {"en": {"doc_sum": bucket_loss.sum(1).tolist(), "doc_n": counts.sum(1).tolist(),
                   "tail": [True, False], "position_metrics": metrics}}


def test_positions_fixture_validation():
    record = _position_fixture()["en"]
    checked = phase2_positions.validate_language(record)
    assert checked["doc_n"].tolist() == [40, 550]
    broken = deepcopy(record)
    broken["position_metrics"]["doc_bucket_n"][0][0] -= 1
    with pytest.raises(ValueError, match="bucket counts"):
        phase2_positions.validate_language(broken)
    with pytest.raises(ValueError, match="re-evaluate"):
        phase2_positions.validate_language({"doc_sum": [1]})


def test_positions_synthetic_erosion():
    reference = _position_fixture(content_nll=2, eos_nll=5)
    arm = _position_fixture(content_nll=3, eos_nll=7)
    results = phase2_positions.compare_evals(arm, reference)["languages"]["en"]
    tail = results["tail"]
    assert tail["n_docs"] == 1
    assert tail["total"]["erosion_nats_per_target"] == pytest.approx(41 / 40)
    assert tail["content"]["erosion_nats_per_target"] == 1
    assert tail["eos"]["erosion_nats_per_target"] == 2
    assert tail["eos"]["contribution_nats_per_all_targets"] == pytest.approx(2 / 40)
    assert tail["positions"][1]["total"]["erosion_nats_per_target"] == pytest.approx(9 / 8)
    assert results["head"]["positions"][-1]["total"]["erosion_nats_per_target"] == pytest.approx(6 / 5)
    assert tail["positions"][-1]["total"]["erosion_nats_per_target"] is None
    for result in results.values():
        contribution = "contribution_nats_per_all_targets"
        total = result["total"]["erosion_nats_per_target"]
        assert result["content"][contribution] + result["eos"][contribution] == pytest.approx(total)
        assert sum(p["total"][contribution] for p in result["positions"]) == pytest.approx(total)
    assert results["all"]["total"]["erosion_nats_per_target"] == pytest.approx(592 / 590)
    arm["en"]["tail"] = [False, True]
    with pytest.raises(ValueError, match="paired documents.*tail"):
        phase2_positions.compare_evals(arm, reference)


def test_positions_cli_synthetic_files(tmp_path, capsys):
    arm, reference = tmp_path / "arm.json", tmp_path / "reference.json"
    arm.write_text(json.dumps(_position_fixture(3, 7)))
    reference.write_text(json.dumps(_position_fixture(2, 5)))
    args = ["--arm", str(arm), "--reference", str(reference), "--reference-kind", "gen0"]
    phase2_positions.main(args)
    printed = json.loads(capsys.readouterr().out)
    assert printed["reference_kind"] == "gen0"
    assert printed["sources"] == {"arm": str(arm), "reference": str(reference)}
    output = tmp_path / "nested" / "erosion.json"
    phase2_positions.main(args + ["--output", str(output)])
    assert json.loads(output.read_text()) == printed
    with pytest.raises(SystemExit) as error:
        phase2_positions.main(args + ["--output", str(arm)])
    assert error.value.code == 2
    assert json.loads(arm.read_text()) == _position_fixture(3, 7)


def test_positions_empty_slice():
    fixture = _position_fixture()
    fixture["en"]["tail"] = [False, False]
    tail = phase2_positions.compare_evals(fixture, fixture)["languages"]["en"]["tail"]
    assert tail["n_docs"] == 0
    assert tail["eos"]["erosion_nats_per_target"] is None
    assert tail["total"]["contribution_nats_per_all_targets"] is None


def test_position_metrics_configured_eos_and_tokenizer_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LANGS", ["en"])
    directory = tmp_path / "data" / "en"
    directory.mkdir(parents=True)
    data.write_docs(directory / "heldout", [np.array([1, 9, 2, 7, 0])])
    np.save(directory / "heldout_tail.npy", [True])
    (tmp_path / "data" / "belebele.json").write_text(json.dumps({"en": {}}))
    monkeypatch.setattr(evaluate, "belebele", lambda *args, **kwargs: {})
    model = tiny_model().eval()
    tok = CharTokenizer()
    for configured, expected_ids, expected_count in (([2, 7], [2, 7], 2), (0, [0], 1), (None, [2], 1)):
        model.config.eos_token_id = configured
        result = evaluate.evaluate(model, tok, tmp_path, device="cpu", position_metrics=True)
        metrics = result["en"]["position_metrics"]
        assert metrics["eos_token_ids"] == expected_ids
        assert metrics["doc_eos_n"] == [expected_count]


def test_evaluate_end_to_end(tmp_path, monkeypatch):
    tok = CharTokenizer()
    bb = {}
    for i, lang in enumerate(C.LANGS):
        data.prepare_language(lang, tmp_path, tok, pool_tokens=3000, heldout_docs=20, prefix_docs=5,
                              stream=fake_texts(200, seed=i), log=lambda *_: None)
        bb[lang] = {"passages": ["abc def", "ghi"],
                    "questions": [{"passage": "abc def", "question": "q?", "answers": ["a", "b", "c", "d"],
                                   "correct": 1}]}
    (tmp_path / "data" / "belebele.json").write_text(json.dumps(bb))
    torch.manual_seed(123)
    model = tiny_model().eval()
    out = evaluate.evaluate(model, tok, tmp_path, device="cpu")
    explicit_off = evaluate.evaluate(model, tok, tmp_path, device="cpu", position_metrics=False)
    with monkeypatch.context() as patch:
        patch.setattr(evaluate, "doc_nll", _legacy_doc_nll)
        legacy = evaluate.evaluate(model, tok, tmp_path, device="cpu")
    # chain.py writes exactly json.dumps(ev), with insertion order preserved.
    assert json.dumps(out).encode() == json.dumps(legacy).encode()
    assert json.dumps(out).encode() == json.dumps(explicit_off).encode()
    enriched = evaluate.evaluate(model, tok, tmp_path, device="cpu", position_metrics=True)
    comparison = phase2_positions.compare_evals(enriched, enriched)
    assert comparison["languages"]["en"]["all"]["total"]["erosion_nats_per_target"] == 0
    for lang, result in enriched.items():
        metrics = result.pop("position_metrics")
        assert metrics["version"] == 1 and metrics["eos_token_ids"] == [2]
        assert metrics["buckets"] == [list(b) for b in evaluate.POSITION_BUCKETS]
        np.testing.assert_allclose(np.sum(metrics["doc_bucket_sum"], axis=1), result["doc_sum"], rtol=1e-6)
        np.testing.assert_array_equal(np.sum(metrics["doc_bucket_n"], axis=1), result["doc_n"])
        np.testing.assert_allclose(np.add(metrics["doc_content_sum"], metrics["doc_eos_sum"]),
                                   result["doc_sum"], rtol=1e-6)
        assert list(result) == ["nll", "nll_tail", "nll_head", "doc_nll", "doc_sum", "doc_n", "tail", "belebele"]
    assert json.dumps(out).encode() == json.dumps(enriched).encode()
    assert set(out) == set(C.LANGS)
    r = out["hi"]
    assert np.isfinite(r["nll"]) and np.isfinite(r["nll_tail"]) and len(r["doc_nll"]) == 20
    assert 0 <= r["belebele"]["acc"] <= 1
