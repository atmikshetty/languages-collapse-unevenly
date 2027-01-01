import hashlib
import json
import zipfile

import numpy as np
import pytest

from collapse import data, mix, sample
from collapse.config import SampleCfg
from tests.fakes import CharTokenizer, fake_texts, tiny_model


def test_request_seeds_differ_across_generations():
    a = sample.request_seed(0, 1, "hi", 5)
    assert a != sample.request_seed(0, 2, "hi", 5)
    assert a == sample.request_seed(0, 1, "hi", 5)


def test_produce_meets_budget_and_masks_prefix(tmp_path):
    tok = CharTokenizer()
    data.prepare_language("hi", tmp_path, tok, pool_tokens=2000, heldout_docs=5, prefix_docs=20,
                          stream=fake_texts(100), log=lambda *_: None)
    cfg = SampleCfg(max_new_tokens=16)
    gen = sample.hf_generate(tiny_model().eval(), cfg, eos=2)
    stats = sample.produce(gen, tmp_path, tmp_path / "g0", {"hi": 200}, seed=0, gen=0, cfg=cfg, eos=2,
                           log=lambda *_: None)
    docs = mix.load_synth(mix.synth_path(tmp_path / "g0", "hi"))
    assert mix.loss_tokens(docs) == 200 == stats["hi"]["loss_tokens"]
    assert all(s == 33 and d[0] == 1 for d, s in docs)
    assert all(d[-1] == 2 for d, _ in docs[:-1])


@pytest.mark.parametrize("close_capped", [True, False])
@pytest.mark.parametrize("natural_eos", [True, False])
def test_hf_cap_flag_and_natural_stops(tmp_path, close_capped, natural_eos):
    data.prepare_language("hi", tmp_path, CharTokenizer(), pool_tokens=2000, heldout_docs=5, prefix_docs=20,
                          stream=fake_texts(100), log=lambda *_: None)
    cfg = SampleCfg(max_new_tokens=16, close_capped=close_capped)
    model = tiny_model(vocab_size=512).eval()
    # Force real CPU generation to exercise each stop condition without relying on
    # a random tiny model happening to sample EOS in a small number of requests.
    model.generation_config.suppress_tokens = [i for i in range(512) if i != 7]
    if natural_eos:
        model.generation_config.suppress_tokens.remove(2)
        model.generation_config.forced_eos_token_id = 2
    stats = sample.produce(sample.hf_generate(model, cfg, eos=2), tmp_path, tmp_path / "g0", {"hi": 200},
                           seed=0, gen=0, cfg=cfg, eos=2, log=lambda *_: None)["hi"]
    docs, capped = mix.load_synth(mix.synth_path(tmp_path / "g0", "hi"), with_capped=True)
    assert mix.loss_tokens(docs) == stats["loss_tokens"] == 200
    assert capped.tolist() == [not natural_eos] * len(docs)
    assert stats["capped_docs"] == (0 if natural_eos else len(docs))
    assert stats["capped_fraction"] == (0.0 if natural_eos else 1.0)
    assert all(s == 33 and d[0] == 1 for d, s in docs)
    if natural_eos or close_capped:
        assert all(d[-1] == 2 for d, _ in docs[:-1])
    else:
        assert all(d[-1] != 2 for d, _ in docs)


@pytest.mark.parametrize("explicit_default", [False, True])
def test_default_payload_matches_legacy_bytes(tmp_path, monkeypatch, explicit_default):
    """Golden NPY bytes/request trace from pre-change commit 0e34b7f.

    Fixture covers multiple rounds, natural EOS, cap exhaustion, EOS at the cap,
    tokens returned after EOS, final-budget clipping, and a zero budget.
    """
    monkeypatch.setattr(sample, "pick_prefixes", lambda root, lang, n, seed, gen:
                        np.tile(np.array([1] + list(range(20, 52)), np.uint32), (n, 1)))
    trace = []

    def generate(prompts, seeds):
        trace.append((prompts, seeds))
        choices = [[7] * 16, [8, 2, 99], [9] * 15 + [2]]
        return [choices[s % 3] for s in seeds]

    kwargs = {"close_capped": True} if explicit_default else {}
    cfg = SampleCfg(max_new_tokens=16, **kwargs)
    stats = sample.produce(generate, tmp_path, tmp_path, {"hi": 5000, "en": 1500, "sw": 0},
                           3, 2, cfg, 2, log=lambda *_: None)
    expected = {
        "hi": ["a9e2f80eb59e4dad6c40187aee5ff7c3d12be204902f8f3141df24435cd36a37",
               "c68852e6c034c15970d30b0f940ae624575bc5d0b1d37a71fef623d8f8ee380e",
               "eb4df69486a6f7a5b83ee083c46cfffbfb9999e3f5459f7c9def4eeda44c4fcc"],
        "en": ["44f1d526ec55ce4d901b4c47a83f05c71ec569aec658028932047e638d0f349a",
               "b0d6a43af08b89f78e24f1f166fd560e0b2112cabfabaec7d71e2d28b8f2fa6c",
               "be370547947cbfc65992105cf41ecd8e38df54592f25fb5d1738e99f68d8b99c"],
        "sw": ["b3806cfdd39c236e0175fa1cdf64c61dd3fc252e9a16b4cc5215c222a26a5255",
               "f6df0000bed676f0a4b777e2a1d915b6608dab452e11737f82c685cebf0e8ba7",
               "e734dac55ea9fbbe782af2d8c02c3c5992131906228afb2aaaf137d6f3ed74db"],
    }
    for lang, hashes in expected.items():
        with zipfile.ZipFile(mix.synth_path(tmp_path, lang)) as archive:
            got = [hashlib.sha256(archive.read(name + ".npy")).hexdigest()
                   for name in ["tokens", "offsets", "loss_start"]]
            assert got == hashes
        docs, capped = mix.load_synth(mix.synth_path(tmp_path, lang), with_capped=True)
        assert len(capped) == len(docs) == stats[lang]["docs"]
    assert hashlib.sha256(json.dumps(trace).encode()).hexdigest() == (
        "3b582c3a51eb59e2eadd908b54384f9764063b7e67400edcee9abfb00d6ac0d1")
    assert [(stats[lang]["docs"], stats[lang]["requests"], stats[lang]["rounds"])
            for lang in expected] == [(426, 444, 2), (142, 164, 2), (0, 0, 0)]


@pytest.mark.parametrize("close_capped", [True, False])
def test_mixed_cap_metadata_includes_natural_eos_at_cap(tmp_path, monkeypatch, close_capped):
    prefix = [1, 11, 12]
    monkeypatch.setattr(sample, "pick_prefixes", lambda root, lang, n, seed, gen:
                        np.tile(np.array(prefix, np.uint32), (n, 1)))

    def generate(prompts, seeds):
        choices = [[2, 99], [7] * 4, [8, 9, 10, 2]]
        return [choices[i % 3] for i in range(len(prompts))]

    cfg = SampleCfg(prefix_tokens=2, max_new_tokens=4, close_capped=close_capped)
    budget = 10 if close_capped else 9
    stats = sample.produce(generate, tmp_path, tmp_path, {"hi": budget}, 0, 0, cfg, 2,
                           log=lambda *_: None)["hi"]
    docs, capped = mix.load_synth(mix.synth_path(tmp_path, "hi"), with_capped=True)
    continuations = [[2], [7] * 4 + ([2] if close_capped else []), [8, 9, 10, 2]]
    assert [d.tolist() for d, _ in docs] == [prefix + o for o in continuations]
    assert capped.tolist() == [False, True, False]
    assert mix.loss_tokens(docs) == stats["loss_tokens"] == budget
    assert stats["capped_docs"] == 1 and stats["capped_fraction"] == 1 / 3


@pytest.mark.parametrize("close_capped", [True, False])
@pytest.mark.parametrize("budget", [0, 1, 4])
def test_cap_metadata_tracks_generation_before_budget_trim(tmp_path, monkeypatch, close_capped, budget):
    monkeypatch.setattr(sample, "pick_prefixes", lambda root, lang, n, seed, gen:
                        np.tile(np.array([1, 11], np.uint32), (n, 1)))

    def generate(prompts, seeds):
        return [[8, 9, 2]] + [[7] * 4 for _ in prompts[1:]]

    cfg = SampleCfg(prefix_tokens=1, max_new_tokens=4, close_capped=close_capped)
    stats = sample.produce(generate, tmp_path, tmp_path, {"hi": budget}, 0, 0, cfg, 2,
                           log=lambda *_: None)["hi"]
    docs, capped = mix.load_synth(mix.synth_path(tmp_path, "hi"), with_capped=True)
    assert capped.tolist() == {0: [], 1: [False], 4: [False, True]}[budget]
    assert mix.loss_tokens(docs) == stats["loss_tokens"] == budget
    assert stats["capped_docs"] == (1 if budget == 4 else 0)
    assert stats["capped_fraction"] == (0.5 if budget == 4 else 0.0)
    if docs:
        assert docs[-1][0][-1] != 2  # budget clipping itself does not set the cap flag


def test_open_1536_cap_packs_with_masked_next_prefix(tmp_path, monkeypatch):
    from collapse.train import pack

    prefix = np.array([1] + [11] * 32, np.uint32)
    monkeypatch.setattr(sample, "pick_prefixes", lambda root, lang, n, seed, gen: np.tile(prefix, (n, 1)))
    cfg = SampleCfg(max_new_tokens=1536, close_capped=False)
    stats = sample.produce(lambda prompts, seeds: [[7] * 1536 for _ in prompts], tmp_path, tmp_path,
                           {"hi": 4608}, 0, 0, cfg, 2, log=lambda *_: None)["hi"]
    docs, capped = mix.load_synth(mix.synth_path(tmp_path, "hi"), with_capped=True)
    assert mix.loss_tokens(docs) == stats["loss_tokens"] == 4608
    assert [len(d) for d, _ in docs] == [1569] * 3
    assert capped.tolist() == [True] * 3
    tokens, labels = pack(docs, 2048, np.random.default_rng(0))
    assert tokens.shape == labels.shape == (2, 2048)
    x, y = tokens.numpy(), labels.numpy()
    assert np.all(y[(x == 1) | (x == 11)] == -100)  # every next BOS/prefix stays masked
    assert np.all(y[x == 7] == 7)
    assert not np.any(y == 2)
    tok = CharTokenizer()
    assert tok.decode(docs[0][0][33:]) == tok.decode([7] * 1536 + [2])


def test_vllm_1536_cap_sizes_context_without_gpu(monkeypatch):
    import sys
    from types import SimpleNamespace

    import torch

    seen = {}

    def llm(**kwargs):
        seen["engine"] = kwargs

        def generate(prompts, params, use_tqdm):
            seen["params"] = params
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7] * params.max_tokens)])
                    for _ in prompts]

        return SimpleNamespace(generate=generate)

    # Neither vLLM nor CUDA is initialized: only adapter argument plumbing runs.
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm, SamplingParams=SimpleNamespace))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (16 * 2**30, 16 * 2**30))
    cfg = SampleCfg(max_new_tokens=1536, close_capped=False)
    generate = sample.vllm_generate("unused-no-weights", cfg)
    assert generate([[1] + [11] * 32], [0]) == [[7] * 1536]
    assert seen["engine"]["max_model_len"] == 1577 < 4096
    assert seen["params"].max_tokens == 1536


@pytest.mark.parametrize("kwargs", [
    {"stopping_mode": "typo"}, {"stopping_mode": "q0g"},
    {"stopping_mode": "q0g", "close_capped": False, "top_p": .9},
    {"stopping_mode": "qg0", "close_capped": False, "temperature": .7},
    {"stopping_mode": "q0g", "close_capped": False, "engines": 3},
])
def test_anchored_config_rejects_ambiguous_distributions(kwargs):
    with pytest.raises(ValueError):
        SampleCfg(**kwargs)


def test_stop_draw_endpoints_and_full_stop_set():
    assert sample.draw_stopping([7, 8], [[0, 1], [0, 0]], (2, 3), 9) == [3]
    assert sample.draw_stopping([7, 8], [[0, 0], [1, 0]], (2, 3), 9) == [7, 2]
    assert sample.draw_stopping([7, 8], [[0], [0]], 2, 9) == [7, 8]
    with pytest.raises(ValueError, match="banned"):
        sample.draw_stopping([2], [[0]], 2, 9)
    with pytest.raises(ValueError, match="shape"):
        sample.draw_stopping([7], [[0, 0]], 2, 9)


def test_hazard_prefill_aligns_before_content_and_masks_padding():
    import torch

    torch.manual_seed(91)
    model = tiny_model(vocab_size=16).eval()
    ps, cs = [[1, 5], [1, 7, 8]], [[6, 9, 4], [5, 6]]
    got = sample.hf_stop_probs(model, ps, cs, (2, 3), batch_size=2, chunk_tokens=1)
    with torch.inference_mode():
        for p, c, actual in zip(ps, cs, got):
            expected = []
            for t in range(len(c)):
                logits = model(torch.tensor([p + c[:t]])).logits[0, -1].float()
                expected.append(logits.softmax(-1)[[2, 3]].numpy())
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)


def test_identical_tiny_models_match_plain_sampling_in_distribution():
    """Independent streams need equality in law, not identical seeded paths.

    Compare length, first-token and second-token joint marginals. The tolerance
    is a simultaneous two-sample Hoeffding bound (alpha=1e-4), fixed in advance.
    """
    import torch
    from collections import Counter

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(44)
        model = tiny_model(vocab_size=8).eval()
        n, cap = 1200, 4
        ps, ss = [[1, 5]] * n, list(range(n))
        plain = sample.hf_generate(model, SampleCfg(max_new_tokens=cap), 2)(ps, ss)
        cfg = SampleCfg(max_new_tokens=cap, close_capped=False, stopping_mode="q0g")
        anchored = sample.hf_generate(model, cfg, 2, anchor_model=model)(ps, ss)
        def events(rows):
            return [Counter(len(x) for x in rows), Counter(x[0] for x in rows),
                    Counter(tuple(x[:2]) for x in rows)]
        comparisons = sum(len(set(a) | set(b)) for a, b in zip(events(plain), events(anchored)))
        bound = float(np.sqrt(2 * np.log(4 * comparisons / 1e-4) / n))
        max_gap = max(abs(a[key] - b[key]) / n for a, b in zip(events(plain), events(anchored))
                      for key in set(a) | set(b))
        print(f"identical models: n={n}, max marginal gap={max_gap:.6f}, bound={bound:.6f}")
        assert max_gap < bound
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("mode", ["q0g", "qg0"])
def test_never_stopping_content_matches_anchor_stop_rate(mode):
    import torch
    from types import SimpleNamespace

    class ConstantModel(torch.nn.Module):
        """Tiny exact LM: constant probabilities, including truly zero EOS."""
        def __init__(self, probabilities):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor(probabilities).log(), requires_grad=False)
            self.config = SimpleNamespace(vocab_size=4)

        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(logits=self.logits.expand(*input_ids.shape, 4))

        def get_decoder(self):
            logits = self.logits
            return lambda input_ids, attention_mask=None: SimpleNamespace(
                last_hidden_state=logits.expand(*input_ids.shape, 4))

        def get_output_embeddings(self):
            return torch.nn.Identity()

    content = ConstantModel([.3, .3, 0, .4]).eval()
    hazard = ConstantModel([.2, .2, .2, .4]).eval()
    current, anchor = (content, hazard) if mode == "q0g" else (hazard, content)
    n, cap = 4000, 4
    cfg = SampleCfg(stopping_mode=mode, close_capped=False, max_new_tokens=cap)
    rows = sample.hf_generate(current, cfg, 2, anchor_model=anchor)([[1]] * n, list(range(n)))
    observed = sum(2 in x for x in rows) / n
    expected = 1 - .8 ** cap
    bound = float(np.sqrt(np.log(2 / 1e-5) / (2 * n)))
    print(f"{mode}: n={n}, stop rate={observed:.6f}, expected={expected:.6f}, bound={bound:.6f}")
    assert abs(observed - expected) < bound
    assert all(len(x) <= cap for x in rows)
    assert all(2 not in x[:-1] for x in rows)


@pytest.mark.parametrize("mode", ["q0g", "qg0"])
def test_vllm_anchored_routes_roles_and_bans_stops_exactly(monkeypatch, mode):
    import sys
    from types import SimpleNamespace
    import torch

    seen = {}
    def llm(**kwargs):
        seen["engine"] = kwargs
        def generate(prompts, params, use_tqdm):
            seen["params"] = params
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7] * params.max_tokens)])
                    for _ in prompts]
        return SimpleNamespace(generate=generate)
    def load(path):
        seen["hazard"] = path
        return "fake-hazard-model"
    def score(model, prompts, contents, ids):
        assert model == "fake-hazard-model" and ids == (2, 3)
        return [np.array([[0, 0], [0, 1], [0, 0]]) for _ in prompts]
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm, SamplingParams=SimpleNamespace))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (16 * 2**30, 16 * 2**30))
    monkeypatch.setattr(sample, "hf_stop_probs", score)
    cfg = SampleCfg(stopping_mode=mode, close_capped=False, max_new_tokens=3)
    gen = sample.anchored_vllm_generate("current", "anchor", cfg, 12, (2, 3), load_hazard=load)
    assert gen([[1, 6]], [17]) == [[7, 3]]
    assert seen["engine"]["model"] == ("current" if mode == "q0g" else "anchor")
    assert seen["engine"]["generation_config"] == "vllm"
    assert seen["hazard"] == ("anchor" if mode == "q0g" else "current")
    assert seen["params"].logit_bias == {2: -float("inf"), 3: -float("inf")}
    assert seen["params"].ignore_eos is True
    assert seen["params"].top_p == seen["params"].temperature == 1


def test_anchored_produce_preserves_secondary_stop_and_censored_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "pick_prefixes", lambda root, lang, n, seed, gen:
                        np.tile(np.array([1, 6], np.uint32), (n, 1)))
    cfg = SampleCfg(stopping_mode="q0g", close_capped=False, max_new_tokens=3)
    def generate(prompts, seeds):
        return [[7, 3]] + [[8] * 3 for _ in prompts[1:]]
    stats = sample.produce(generate, tmp_path, tmp_path, {"hi": 5}, 0, 1, cfg, (2, 3),
                           log=lambda *_: None)["hi"]
    docs, capped = mix.load_synth(mix.synth_path(tmp_path, "hi"), with_capped=True)
    assert [x.tolist() for x, _ in docs] == [[1, 6, 7, 3], [1, 6, 8, 8, 8]]
    assert capped.tolist() == [False, True]
    assert stats["stop_ids"] == [2, 3] and stats["cap_policy"] == "right_censored_open"


def test_anchor_resolution_is_local_unique_and_never_falls_back_to_base(tmp_path):
    out = tmp_path / "model" / "P2-s0" / "gen1"
    with pytest.raises(ValueError, match="found 0"):
        sample.resolve_anchor_ckpt("current", out, 0)
    anchor = tmp_path / "model" / "gen0-default-s0" / "ckpt"
    anchor.mkdir(parents=True)
    assert sample.resolve_anchor_ckpt("current", out, 0) == str(anchor)
    assert sample.resolve_anchor_ckpt("current", out, 0, "explicit") == "explicit"
    assert sample.resolve_anchor_ckpt("current", anchor.parent, 0) == "current"
    (anchor.parent.parent / "gen0-swap-s0" / "ckpt").mkdir(parents=True)
    with pytest.raises(ValueError, match="found 2"):
        sample.resolve_anchor_ckpt("current", out, 0)


def test_gate_phases_have_new_paths_common_teacher_and_explicit_batch_budgets(tmp_path):
    from collapse import config as C
    from collapse.chain import gen_dir

    gate = {k: v for k, v in C.PHASES.items() if k.startswith("p2gate-")}
    old_runs = {v.run_name for k, v in C.PHASES.items() if k not in gate}
    assert len(gate) == 11
    assert len({p.run_name for p in gate.values()}) == len(gate)
    assert not old_runs.intersection(p.run_name for p in gate.values())
    source = gate["p2gate-native-v1"]
    for name, p in gate.items():
        assert p.model == "apertus-0.5b" and p.seeds == (0,)
        assert p.train.micro_batch == 8 and p.train.compile
        assert p.gen0_source == ("" if name == source.name else source.name)
        for a in p.arms:
            assert a.startswith("P2_") and C.ARMS[a].name == a
            assert C.ARMS[a].shares == C.DEFAULT_SHARES and not C.ARMS[a].chained
            assert "p2gate-" in str(gen_dir(tmp_path, p, C.ARMS[a], 0, 1))
    assert gate["p2gate-b4eta2-fixed30m-v1"].tokens_per_gen == 30_000_000
    assert gate["p2gate-b4eta2-fresh120m-v1"].tokens_per_gen == 120_000_000
    for key in ("p2gate-b4eta2-fixed30m-v1", "p2gate-b4eta2-fresh120m-v1"):
        assert gate[key].train.lr == 6e-5 and gate[key].train.global_batch_tokens == 524288
    cap = gate["p2gate-capfix-v1"].sample
    assert not cap.close_capped and cap.max_new_tokens == 1536
    assert source.train.lr == 3e-5 and source.train.global_batch_tokens == 131072


