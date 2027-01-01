import math
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from collapse import curvature as c
from collapse.data import write_docs
from tests.fakes import tiny_model


def test_hutchinson_quadratic_exact_and_standard_error():
    x = torch.tensor([0.2, -0.4, 0.8], dtype=torch.float64, requires_grad=True)
    matrix = torch.tensor([[2., 0.3, -0.1], [0.3, 4., 0.2], [-0.1, 0.2, 6.]],
                          dtype=torch.float64)
    exact = torch.autograd.functional.hessian(lambda z: z @ matrix @ z / 2, x).trace()
    result = c.hutchinson_trace(x @ matrix @ x / 2, [x], probes=256, seed=7)
    assert result["trace"] == pytest.approx(float(exact), abs=0.12)
    assert result["standard_error"] == pytest.approx(
        np.std(result["probe_values"], ddof=1) / math.sqrt(256))
    assert x.grad is None


def test_hutchinson_handles_unused_and_linear_parameters():
    x = torch.tensor([1., 2.], requires_grad=True)
    unused = torch.ones(2, requires_grad=True)
    result = c.hutchinson_trace((x.square() * torch.tensor([2., 3.])).sum(), [x, unused], probes=4)
    assert result["trace"] == 10.0
    assert result["standard_error"] == 0.0
    assert c.hutchinson_trace(x.sum(), [x], probes=1)["standard_error"] is None
    with pytest.raises(ValueError):
        c.hutchinson_trace(x.sum(), [x], probes=0)


def test_fisher_equals_brute_force_not_squared_batch_gradient():
    x = torch.tensor([0.3, -0.7], dtype=torch.float64, requires_grad=True)
    losses = torch.stack(((x - 1).square().sum(), (x + 2).square().sum()))
    brute = sum(float(torch.autograd.grad(loss, x, retain_graph=True)[0].square().sum())
                for loss in losses)
    batch_gradient = torch.autograd.grad(losses.mean(), x, retain_graph=True)[0]
    result = c.empirical_fisher_trace(losses, [x])
    assert result["sum_squared_gradient_norms"] == pytest.approx(brute)
    assert result["trace"] == pytest.approx(brute / 2)
    assert result["trace"] != pytest.approx(float(batch_gradient.square().sum()))
    assert result["probe_count"] == 0 and result["standard_error"] is None


def test_parameter_subset_and_state_restoration():
    model = tiny_model(vocab_size=16).train()
    model.model.layers[0].eval()
    selected = c.select_parameters(model, last_k_layers=1)
    assert all("layers.1." in name for name, _ in selected)
    assert len(c.select_parameters(model, parameter_pattern=r"lm_head\.weight$")) == 1
    modes = [m.training for m in model.modules()]
    with pytest.raises(RuntimeError, match="restore"):
        with c._measurement_mode(model, [p for _, p in selected]):
            assert not model.training and not model.config.use_cache
            assert not model.model.embed_tokens.weight.requires_grad
            raise RuntimeError("restore")
    assert [m.training for m in model.modules()] == modes
    assert model.config.use_cache
    assert all(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError):
        c.select_parameters(model, last_k_layers=3)
    with pytest.raises(ValueError):
        c.select_parameters(model, parameter_pattern="does_not_exist")


def test_tiny_model_hessian_matches_exact_head_trace():
    torch.manual_seed(4)
    model = tiny_model(vocab_size=8).eval()
    docs = [np.array([1, 4, 5, 2]), np.array([1, 3, 2])]
    result = c.document_curvature(model, docs, probes=1024, seed=9,
                                  parameter_pattern=r"lm_head\.weight$", fisher_mode="none")
    for doc, record in zip(docs, result["documents"]):
        with torch.no_grad():
            x = torch.tensor(doc).unsqueeze(0)
            hidden = model.get_decoder()(input_ids=x, use_cache=False).last_hidden_state[:, :-1]
            probs = model.lm_head(hidden).softmax(-1)
            # Exact CE Hessian trace for a linear head with fixed hidden states.
            exact = ((1 - probs.square().sum(-1)) * hidden.square().sum(-1)).mean()
        assert record["hessian"]["trace"] == pytest.approx(float(exact), rel=0.08)
        assert abs(record["hessian"]["trace"] - float(exact)) < 4 * record["hessian"]["standard_error"]


@pytest.mark.parametrize("mode", ["token", "document"])
def test_tiny_model_fisher_and_micro_batches_match_brute_force(mode):
    torch.manual_seed(2)
    model = tiny_model(vocab_size=8).train()
    docs = [np.array([1, 4, 5, 2]), np.array([1, 3, 2])]
    options = dict(probes=2, seed=11, parameter_pattern=r"lm_head\.weight$", fisher_mode=mode)
    result = c.document_curvature(model, docs, micro_batch=2, **options)
    solo = c.document_curvature(model, docs, micro_batch=1, **options)
    assert model.training and all(p.grad is None for p in model.parameters())
    model.eval()
    for doc, record, single in zip(docs, result["documents"], solo["documents"]):
        x = torch.tensor(doc).unsqueeze(0)
        losses = F.cross_entropy(model(input_ids=x).logits[0, :-1], x[0, 1:], reduction="none")
        examples = losses if mode == "token" else losses.mean().reshape(1)
        brute = sum(float(torch.autograd.grad(loss, model.lm_head.weight, retain_graph=True)[0]
                          .square().sum()) for loss in examples)
        assert record["fisher"]["sum_squared_gradient_norms"] == pytest.approx(brute, rel=1e-5)
        assert record["hessian"]["probe_values"] == pytest.approx(single["hessian"]["probe_values"], rel=1e-5)
        assert record["fisher"]["trace"] == pytest.approx(single["fisher"]["trace"], rel=1e-5)


def test_language_aggregation_preserves_shared_probe_covariance():
    records = [{"target_count": n, "nll": loss, "hessian": c.probe_summary(values),
                "fisher": {"trace": value, "sum_squared_gradient_norms": value,
                           "example_count": 1, "example_unit": "document_mean_nll"}}
               for n, loss, values, value in [(1, 2., [0., 4.], 3.), (3, 4., [4., 0.], 7.)]]
    result = c.aggregate_documents(records)
    assert result["hessian"]["probe_values"] == [3., 1.]
    assert result["hessian"]["trace"] == 2.
    assert result["hessian"]["standard_error"] == 1.
    assert result["nll"] == 3.5
    assert result["fisher"]["trace"] == 5.
    assert result["fisher"]["sum_squared_gradient_norms"] == 10.


def test_heldout_layout_and_original_document_indices(tmp_path):
    path = tmp_path / "data" / "en"
    path.mkdir(parents=True)
    docs = [np.array([1, token, 2]) for token in [3, 4, 5, 6]]
    write_docs(path / "heldout", docs)
    np.save(path / "heldout_tail.npy", [False, True, False, True])
    model = tiny_model(vocab_size=8)
    options = dict(probes=2, parameter_pattern=r"lm_head\.weight$", micro_batch=2)
    result = c.heldout_curvature(model, tmp_path, "en", max_docs=None, **options)
    assert [r["doc_index"] for r in result["documents"]] == [1, 3]
    assert all(r["tail"] for r in result["documents"])
    assert result["summary"]["target_count"] == 4
    sampled = c.heldout_curvature(model, tmp_path, "en", max_docs=1, seed=7, **options)
    assert sampled["selection"]["available_documents"] == 2
    assert sampled["selection"]["selected_documents"] == 1
    np.save(path / "heldout_tail.npy", [True])
    with pytest.raises(ValueError, match="inconsistent"):
        c.heldout_curvature(model, tmp_path, "en", **options)


def test_cli_local_only_with_tiny_model(tmp_path, monkeypatch):
    import transformers

    path = tmp_path / "data" / "en"
    path.mkdir(parents=True)
    write_docs(path / "heldout", [np.array([1, 4, 2])])
    np.save(path / "heldout_tail.npy", [True])
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "out" / "curvature.json"
    calls = []

    def load(where, **kwargs):
        calls.append((where, kwargs))
        return tiny_model(vocab_size=8)

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    args = [str(checkpoint), "--root", str(tmp_path), "--output", str(output), "--langs", "en",
            "--probes", "2", "--last-k-layers", "1"]
    c.main(args)
    result = json.loads(output.read_text())
    assert calls[0][1]["local_files_only"] is True
    assert calls[0][1]["attn_implementation"] == "eager"
    assert result["device"] == "cpu"
    assert result["languages"]["en"]["summary"]["hessian"]["probe_count"] == 2
    assert result["languages"]["en"]["documents"][0]["doc_index"] == 0
    with pytest.raises(SystemExit):
        c.main(args)
    assert len(calls) == 1  # refuse overwrites before loading a checkpoint


def test_hutchinson_preserves_rng_and_existing_gradients():
    x = torch.tensor([1., 2.], requires_grad=True)
    x.grad = torch.tensor([7., 8.])
    rng = torch.random.get_rng_state().clone()
    first = c.hutchinson_trace(x.square().sum(), [x], probes=8, seed=3)
    second = c.hutchinson_trace(x.square().sum(), [x], probes=8, seed=3)
    assert first == second
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(x.grad, torch.tensor([7., 8.]))


def test_last_layer_bf16_double_backward_and_no_grad_caller():
    torch.manual_seed(1)
    model = tiny_model(vocab_size=8).eval()
    with torch.no_grad():
        result = c.document_curvature(model, [np.array([1, 4, 2])], probes=2,
                                      last_k_layers=1, bf16=True)
    record = result["documents"][0]
    assert math.isfinite(record["hessian"]["trace"])
    assert record["fisher"]["trace"] >= 0
    assert result["bf16_autocast"]
    assert all(p.grad is None for p in model.parameters())


def test_invalid_measurement_requests_fail_early():
    model = tiny_model(vocab_size=8)
    with pytest.raises(ValueError, match="need documents"):
        c.document_curvature(model, [], probes=1)
    with pytest.raises(ValueError, match="at least one target"):
        c.document_curvature(model, [np.array([1])], probes=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        c.select_parameters(model, last_k_layers=1, parameter_pattern="weight")
    with pytest.raises(ValueError, match="empty set"):
        c.aggregate_documents([])
