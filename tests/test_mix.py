import numpy as np
import pytest

from collapse import config as C
from collapse import data, mix
from tests.fakes import CharTokenizer, fake_texts

T = 4000  # tokens per generation in tests


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("root")
    tok = CharTokenizer()
    for i, lang in enumerate(C.LANGS):
        pool = C.real_slice_tokens(lang, T) * 3 + 2000
        data.prepare_language(lang, r, tok, pool_tokens=pool, heldout_docs=5, prefix_docs=5,
                              stream=fake_texts(2000, seed=i), log=lambda *_: None)
    return r


def fake_synth(gen_dir, langs, n_tokens=3000, start=7):
    for lang in langs:
        docs = [(np.arange(40, dtype=np.uint32) + start, 33) for _ in range(n_tokens // 7 + 1)]
        mix.save_synth(mix.synth_path(gen_dir, lang), docs)


def budgets(arm):
    return {lang: int(arm.shares[lang] * T) for lang in C.LANGS}


def test_gen0_is_real_and_exact(root):
    rng = np.random.default_rng(0)
    out = mix.build(root, C.ARMS["A"], 0, T, [], rng)
    for lang, docs in out.items():
        assert mix.loss_tokens(docs) == budgets(C.ARMS["A"])[lang]
        assert all(s == 0 for _, s in docs)


def test_replace_uses_only_synthetic(root, tmp_path):
    fake_synth(tmp_path / "g0", C.LANGS)
    out = mix.build(root, C.ARMS["A"], 1, T, [tmp_path / "g0"], np.random.default_rng(0))
    assert all(s == 33 for docs in out.values() for _, s in docs)
    assert mix.loss_tokens(out["sw"]) == budgets(C.ARMS["A"])["sw"]


def test_en_only_keeps_other_languages_real(root, tmp_path):
    fake_synth(tmp_path / "g0", ["en"])
    out = mix.build(root, C.ARMS["D"], 1, T, [tmp_path / "g0"], np.random.default_rng(0))
    assert all(s == 33 for _, s in out["en"])
    assert all(s == 0 for _, s in out["hi"])


def test_anchor_mixes_ten_percent_real(root, tmp_path):
    fake_synth(tmp_path / "g0", C.LANGS)
    out = mix.build(root, C.ARMS["C"], 1, T, [tmp_path / "g0"], np.random.default_rng(0))
    real = sum(len(d) - s for d, s in out["en"] if s == 0)
    assert real == round(0.1 * budgets(C.ARMS["C"])["en"])
    assert mix.loss_tokens(out["en"]) == budgets(C.ARMS["C"])["en"]


def test_accumulate_draws_from_real_and_all_synth(root, tmp_path):
    fake_synth(tmp_path / "g0", C.LANGS, start=7)
    fake_synth(tmp_path / "g1", C.LANGS, start=50)
    out = mix.build(root, C.ARMS["B"], 2, T, [tmp_path / "g0", tmp_path / "g1"], np.random.default_rng(0))
    kinds = {(s, int(d[0])) for d, s in out["en"]}
    assert (33, 7) in kinds and (33, 50) in kinds and any(s == 0 for s, _ in kinds)


def test_swap_shares(root):
    out = mix.build(root, C.ARMS["S"], 0, T, [], np.random.default_rng(0))
    assert mix.loss_tokens(out["sw"]) == int(0.15 * T)
    assert mix.loss_tokens(out["hi"]) == int(0.10 * T)


def test_real_slices_do_not_overlap(root):
    a = mix.real_docs(root, "hi", 0, T)
    b = mix.real_docs(root, "hi", 1, T)
    assert not {d.tobytes() for d, _ in a} & {d.tobytes() for d, _ in b}


def test_synth_roundtrip(tmp_path):
    docs = [(np.arange(5, dtype=np.uint32), 2), (np.arange(9, dtype=np.uint32), 3)]
    mix.save_synth(tmp_path / "s.npz", docs)
    back = mix.load_synth(tmp_path / "s.npz")
    assert [(list(d), s) for d, s in back] == [(list(d), s) for d, s in docs]


def test_synth_roundtrip_with_capped(tmp_path):
    docs = [(np.array([1, 7, 8], np.uint32), 1), (np.array([1, 9, 2], np.uint32), 1)]
    path = tmp_path / "s.npz"
    mix.save_synth(path, docs, capped=[True, False])
    back, capped = mix.load_synth(path, with_capped=True)
    assert [(d.tobytes(), s) for d, s in back] == [(d.tobytes(), s) for d, s in docs]
    assert capped.dtype == np.bool_
    assert capped.tolist() == [True, False]
    assert [(d.tobytes(), s) for d, s in mix.load_synth(path)] == [(d.tobytes(), s) for d, s in docs]


def test_load_old_synth_without_capped(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, tokens=np.array([1, 7, 2, 1, 8, 9, 2], np.uint32),
             offsets=np.array([0, 3, 7], np.int64), loss_start=np.array([1, 1], np.int64))
    back = mix.load_synth(path)
    assert [(d.tolist(), s) for d, s in back] == [([1, 7, 2], 1), ([1, 8, 9, 2], 1)]
    _, capped = mix.load_synth(path, with_capped=True)
    assert capped is None  # unknown, not evidence that old documents were uncapped


@pytest.mark.parametrize("capped", [[True], [[True, False]]])
def test_save_synth_rejects_misaligned_capped(tmp_path, capped):
    docs = [(np.array([1, 7, 2], np.uint32), 1)] * 2
    with pytest.raises(ValueError, match="one boolean per document"):
        mix.save_synth(tmp_path / "bad.npz", docs, capped=capped)


def test_empty_synth_with_capped(tmp_path):
    path = tmp_path / "empty.npz"
    mix.save_synth(path, [], capped=[])
    docs, capped = mix.load_synth(path, with_capped=True)
    assert docs == []
    assert capped.shape == (0,) and capped.dtype == np.bool_
