"""Freeze historical document boundaries and verify the opt-in two-slice envelope."""

import math

import numpy as np
import pytest

from collapse import config as C, data, mix

# Explicit snapshot from the checkout before p2share-v1 was introduced. Do not
# derive the reference shares/sizes from the code whose compatibility we test.
LEGACY_MAX_SHARES = {"en": .50, "hi": .15, "bn": .15, "sw": .15, "hi_latn": .10}
LEGACY_PHASES = {
    "pilot": (30_000_000, 2), "main-small": (30_000_000, 5),
    "main-small-s1": (30_000_000, 5), "main-large": (30_000_000, 5),
    "smoke": (600_000, 1), "p2gate-native-v1": (30_000_000, 1),
    "p2gate-capfix-v1": (30_000_000, 1), "p2gate-q0g-v1": (30_000_000, 1),
    "p2gate-qg0-v1": (30_000_000, 1), "p2gate-b4eta2-fixed30m-v1": (30_000_000, 1),
    "p2gate-b1eta2-v1": (30_000_000, 1), "p2gate-b4eta2-fresh120m-v1": (120_000_000, 1),
    "p2gate-capfix-g2-v1": (30_000_000, 2), "p2gate-q0g-g2-v1": (30_000_000, 2),
    "p2gate-qg0-g2-v1": (30_000_000, 2),
}


def test_snapshot_covers_every_existing_phase():
    # p2gate-r120m-v1 opts into its own slice policy and is tested separately below.
    assert {name for name in C.PHASES
            if not name.startswith(("p2share-", "p2seed-")) and name not in ("p2gate-r120m-v1", C.MATCHED_REAL, C.QWEN_PHASE,
                                                                                                   C.QWEN05_PHASE,
                                                                                                   C.QWEN05LONG_PHASE,
                                                                                                   C.QWEN3B_PHASE)
            and name not in C.EXPOSURE_ALL_PHASES} == set(LEGACY_PHASES)


def test_seed_band_phase_is_native_recipe_in_its_own_run():
    native, band = C.PHASES["p2gate-native-v1"], C.PHASES["p2seed-native-v1"]
    assert band.run_name != native.run_name and 0 not in band.seeds
    assert (band.model, band.arms, band.generations, band.tokens_per_gen) == (
        native.model, native.arms, native.generations, native.tokens_per_gen)
    assert band.train == native.train and band.sample == native.sample and not band.gen0_source
    assert C.MAX_SHARES == LEGACY_MAX_SHARES
    assert {lang: C.real_pool_tokens(lang) for lang in C.LANGS} == {
        "en": 94_500_000, "hi": 28_350_000, "bn": 28_350_000,
        "sw": 28_350_000, "hi_latn": 18_900_000,
    }


@pytest.mark.parametrize("name", LEGACY_PHASES)
def test_every_existing_phase_keeps_identical_document_ranges(name, monkeypatch, tmp_path):
    p = C.PHASES[name]
    tokens, generations = LEGACY_PHASES[name]
    assert (p.tokens_per_gen, p.generations) == (tokens, generations)
    for arm_name in p.arms:
        assert C.ARMS[arm_name].real_slice_policy == "legacy"
    for lang in C.LANGS:
        old_size = int(LEGACY_MAX_SHARES[lang] * tokens * 1.05)
        assert C.real_slice_tokens(lang, tokens) == old_size
        # Whole capped documents, with irregular lengths crossing slice boundaries.
        pattern = np.array([66, 4096, 257, 1024, 4095], dtype=np.int64)
        lengths = np.tile(pattern, math.ceil((generations + 2) * old_size / pattern.sum()))
        offsets = np.r_[0, lengths.cumsum()]

        class TokenRanges:
            def __getitem__(self, key):
                # Encode each selected document's exact original byte/token range
                # without allocating the historical hundreds of millions of tokens.
                return np.array([key.start, key.stop], dtype=np.int64)

        monkeypatch.setattr(mix, "read_docs", lambda path: (TokenRanges(), offsets))
        for g in range(generations + 1):
            old_a = int(np.searchsorted(offsets[:-1], g * old_size, side="left"))
            old_b = int(np.searchsorted(offsets[:-1], (g + 1) * old_size, side="left"))
            expected = [(int(offsets[i]), int(offsets[i + 1])) for i in range(old_a, old_b)]
            actual = mix.real_docs(tmp_path, lang, g, tokens)
            assert [(tuple(doc.tolist()), start) for doc, start in actual] == [(pair, 0) for pair in expected]


def test_envelope_checks_are_opt_in_and_report_exact_deficit():
    offsets = np.array([0, 10, 25, 30, 50, 61])
    # Historical partial and beyond-pool slices are unchanged.
    assert data.slice_doc_range(offsets, 2, 25) == (4, 5)
    assert data.slice_doc_range(offsets, 3, 25) == (5, 5)
    assert data.slice_doc_range(offsets, 1, 25, max_slices=2) == (2, 4)
    with pytest.raises(ValueError, match=r"need 75 pool tokens.*only 61.*short 14"):
        data.slice_doc_range(offsets, 0, 25, max_slices=3)
    with pytest.raises(ValueError, match="generation < 2"):
        data.slice_doc_range(offsets, 2, 25, max_slices=2)
    with pytest.raises(ValueError, match="positive slice size"):
        data.slice_doc_range(offsets, 0, 0, max_slices=2)


def test_unknown_policy_refused():
    with pytest.raises(ValueError, match="unknown real-slice policy"):
        C.real_slice_tokens("en", policy="typo")


SHARE_PHASES = {
    "p2share-sw02-v1": (17_400_000, 4_500_000, 4_500_000, 600_000, 3_000_000),
    "p2share-sw05-v1": (16_500_000, 4_500_000, 4_500_000, 1_500_000, 3_000_000),
    "p2share-sw10-v1": (15_000_000, 4_500_000, 4_500_000, 3_000_000, 3_000_000),
    "p2share-sw30-v1": (9_000_000, 4_500_000, 4_500_000, 9_000_000, 3_000_000),
}


def test_share_phases_have_matching_controls_and_unique_run_paths(tmp_path):
    from collapse.chain import gen_dir, langs_to_sample

    assert {name for name in C.PHASES if name.startswith("p2share-")} == set(SHARE_PHASES)
    previous_runs = {C.PHASES[name].run_name for name in LEGACY_PHASES}
    paths = set()
    for name, budgets in SHARE_PHASES.items():
        p = C.PHASES[name]
        assert p.run_name == name and p.run_name not in previous_runs
        assert p.model == "apertus-0.5b" and p.generations == 1 and p.seeds == (0,)
        assert p.tokens_per_gen == sum(budgets) == 30_000_000
        assert p.train == C.PHASES["p2gate-native-v1"].train
        assert p.sample == C.PHASES["p2gate-native-v1"].sample
        assert p.gen0_source == ""  # share-matched teacher, no default-teacher substitution
        a, r = (C.ARMS[key] for key in p.arms)
        assert a.synthetic == "all" and r.synthetic == "none"
        assert a.shares == r.shares
        for arm in (a, r):
            assert arm.real_slice_policy == C.SHARE_SWEEP_SLICE_POLICY
            assert not arm.accumulate and not arm.chained and arm.real_fraction == 0
            assert tuple(int(arm.shares[l] * p.tokens_per_gen) for l in C.LANGS) == budgets
            assert langs_to_sample(p, arm, 0) == C.LANGS
            assert langs_to_sample(p, arm, 1) == ()
        shared = gen_dir(tmp_path, p, a, 0, 0)
        assert shared == gen_dir(tmp_path, p, r, 0, 0)
        current = {shared, gen_dir(tmp_path, p, a, 0, 1), gen_dir(tmp_path, p, r, 0, 1)}
        assert len(current) == 3 and not paths.intersection(current)
        paths.update(current)


def test_recorded_pools_cover_two_slices_but_not_six():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    metas = json.loads((root / "results/data_meta/data_meta.json").read_text())
    expected_sizes = {"en": 18_270_000, "hi": 4_725_000, "bn": 4_725_000,
                      "sw": 9_450_000, "hi_latn": 3_150_000}
    for lang in C.LANGS:
        assert metas[lang] == json.loads((root / f"results/data_meta/{lang}.json").read_text())
        size = C.real_slice_tokens(lang, policy=C.SHARE_SWEEP_SLICE_POLICY)
        assert size == expected_sizes[lang]
        assert 2 * size <= metas[lang]["train_tokens"]
        # An interior whole-doc slice loses at most MAX_DOC_TOKENS - 1.
        maximum_budget = max(b[C.LANGS.index(lang)] for b in SHARE_PHASES.values())
        assert size - (data.MAX_DOC_TOKENS - 1) >= maximum_budget
    assert 6 * expected_sizes["en"] - metas["en"]["train_tokens"] == 15_119_808
    assert 6 * expected_sizes["sw"] - metas["sw"]["train_tokens"] == 28_349_941


@pytest.fixture
def sweep_root(tmp_path):
    # Tiny deterministic, synthetic real-pool stand-ins. No data source or tokenizer.
    tokens = 100_000
    for lang in C.LANGS:
        size = C.real_slice_tokens(lang, tokens, policy=C.SHARE_SWEEP_SLICE_POLICY)
        docs = [np.arange(97, dtype=np.uint32) + i * 100 for i in range(math.ceil(2 * size / 97) + 1)]
        target = tmp_path / "data" / lang / "train"
        target.parent.mkdir(parents=True)
        data.write_docs(target, docs)
    return tmp_path, tokens


@pytest.mark.parametrize("name", SHARE_PHASES)
def test_share_cells_build_exact_budgets_with_disjoint_matching_real_controls(name, sweep_root, tmp_path):
    from dataclasses import replace

    root, tokens = sweep_root
    p = C.PHASES[name]
    a, r = (C.ARMS[key] for key in p.arms)
    gen0 = mix.build(root, a, 0, tokens, [], np.random.default_rng(0))
    r_gen0 = mix.build(root, r, 0, tokens, [], np.random.default_rng(0))
    control = mix.build(root, r, 1, tokens, [], np.random.default_rng(0))
    synth_dir = tmp_path / "synthetic-gen0"
    for lang in C.LANGS:
        budget = int(a.shares[lang] * tokens)
        assert mix.loss_tokens(gen0[lang]) == mix.loss_tokens(control[lang]) == budget
        assert [d.tobytes() for d, _ in gen0[lang]] == [d.tobytes() for d, _ in r_gen0[lang]]
        assert not {int(d[0]) for d, _ in gen0[lang]} & {int(d[0]) for d, _ in control[lang]}
        sample_tokens = int(a.shares[lang] * tokens * 1.02)
        synth = [(np.arange(130, dtype=np.uint32), 33)] * (sample_tokens // 97 + 1)
        mix.save_synth(mix.synth_path(synth_dir, lang), mix.take_budget(synth, sample_tokens))
    treatment = mix.build(root, a, 1, tokens, [synth_dir], np.random.default_rng(0))
    for lang in C.LANGS:
        assert mix.loss_tokens(treatment[lang]) == int(a.shares[lang] * tokens)
        assert all(s == 33 for _, s in treatment[lang])
    if name != "p2share-sw10-v1":
        # Demonstrate the original failure, rather than merely the new pass.
        with pytest.raises(ValueError, match="tokens available"):
            mix.build(root, replace(a, real_slice_policy="legacy"), 0, tokens, [], np.random.default_rng(0))


def test_short_actual_pool_and_third_slice_refused(sweep_root):
    root, tokens = sweep_root
    policy = C.SHARE_SWEEP_SLICE_POLICY
    with pytest.raises(ValueError, match="sw.*generation < 2"):
        mix.real_docs(root, "sw", 2, tokens, policy=policy)
    target = root / "data/sw/train"
    # Keep valid tiny documents, but shorten the saved pool below the two-slice demand.
    data.write_docs(target, [np.arange(97, dtype=np.uint32)])
    with pytest.raises(ValueError, match=r"sw p2share-v1: need 63,000.*only 97.*short 62,903"):
        mix.real_docs(root, "sw", 0, tokens, policy=policy)


def test_r120m_policy_is_fresh_legacy_slices_one_to_four(tmp_path, monkeypatch):
    """Equal-budget real control: gen 1 = legacy 30M slices 1-4, disjoint from gen0's slice 0."""
    import numpy as np
    from collapse import mix

    size = C.real_slice_tokens("en")
    lengths = np.full(6 * size // 1000, 1000)
    off = np.concatenate([[0], np.cumsum(lengths)])
    flat = np.arange(int(off[-1]), dtype=np.uint32)
    monkeypatch.setattr(mix, "read_docs", lambda _p: (flat, off))
    docs = mix.real_docs(tmp_path, "en", 1, 120_000_000, policy=C.R120M_SLICE_POLICY)
    first, last = int(docs[0][0][0]), int(docs[-1][0][-1])
    assert first >= size and last < 5 * size  # starts after slice 0, ends inside slice 4
    assert sum(len(d) for d, _ in docs) >= 0.98 * 4 * size
    assert C.ARMS["P2_R_120M"].synthetic == "none"
    p = C.PHASES["p2gate-r120m-v1"]
    a = C.PHASES["p2gate-b4eta2-fresh120m-v1"]
    assert (p.train, p.tokens_per_gen, p.generations) == (a.train, a.tokens_per_gen, a.generations)
    with pytest.raises(ValueError, match="only generation 1"):
        mix.real_docs(tmp_path, "en", 2, 120_000_000, policy=C.R120M_SLICE_POLICY)
    monkeypatch.setattr(mix, "read_docs", lambda _p: (flat[: 4 * size], off[: 4 * size // 1000 + 1]))
    with pytest.raises(ValueError, match="pool has"):
        mix.real_docs(tmp_path, "en", 1, 120_000_000, policy=C.R120M_SLICE_POLICY)
