"""Addendum F: fresh-pool disjointness, prep verification, pre-exposure and native stages."""

import functools
import json
from pathlib import Path

import numpy as np
import pytest

from collapse import chain, data, exposure as X, sample
from collapse import config as C
from tests.fakes import CharTokenizer, fake_texts, tiny_model

REPO = Path(__file__).resolve().parents[1]


def test_fresh_docs_excludes_consumed_heldout_short_and_duplicates():
    tok = CharTokenizer()
    long = lambda s: (s + " ") * 30  # noqa: E731  (>= 64 chars -> >= 64 tokens)
    consumed = X.Recorder([long("used"), long("Held")])
    list(consumed)
    rows = [long("used"), long("USED  "), "short", long("new1"), long("new1"), long("heldout-x"), long("new2"),
            long("new3")]
    held = {X.text_keys(long("heldout-x"))[0]}
    docs, st = X.fresh_docs(rows, tok, consumed, held, limit=10**9)
    assert st == {**st, "dup_consumed": 2, "short": 1, "dup_fresh": 1, "heldout_sha1": 1, "kept": 3}
    assert len(docs) == 3 and len(docs[0]) == len(tok([long("new1")])["input_ids"][0]) + 2
    assert all(d[0] == 1 and d[-1] == 2 for d in docs)
    limited, st = X.fresh_docs(rows, tok, consumed, held, limit=200)
    assert st["tokens"] == 200 and sum(map(len, limited)) == 200 and st["truncated_last"]
    trimmed, total = X.trim(docs, 250)
    assert total == 250 and [len(d) for d in trimmed][:-1] == [len(d) for d in docs][:len(trimmed) - 1]


def _small_prep(monkeypatch):
    original = data.prepare_language
    monkeypatch.setattr(data, "prepare_language",
                        functools.partial(original, pool_tokens=4000, heldout_docs=10, prefix_docs=20))
    monkeypatch.setattr(C, "EXPOSURE_MAX_TOKENS", 6000)
    monkeypatch.setattr(C, "EXPOSURE_MIN_TOKENS", 1000)
    monkeypatch.setattr(data, "prepare_belebele", lambda root: (root / "data" / "belebele.json").write_text("{}"))


def _stream_fn(lang, rev, split="train", shuffle=True):
    seed = C.LANGS.index(lang) + (100 if split == "test" else 0)
    n = 40 if split == "test" else (1200 if lang == "en" else 400)
    return iter(fake_texts(n, seed=seed, words=40))


def _manifest(root):
    files = {f"data/{l}/{n}": X.sha256(root / "data" / l / n) for l in C.LANGS for n in X.POOL_FILES}
    return {"base": {}, "files": files, "source_manifests": {l: {"revision": "r"} for l in C.LANGS}}


def test_prepare_verifies_replay_and_matches_n(tmp_path, monkeypatch):
    _small_prep(monkeypatch)
    tok = CharTokenizer()
    ref = tmp_path / "ref"
    for lang in C.LANGS:
        data.prepare_language(lang, ref, tok, stream=_stream_fn(lang, "r"))
    manifest = _manifest(ref)
    held = {l: [] for l in C.LANGS}
    receipt = X.prepare(tmp_path / "vol", manifest, held, log=lambda *_: None, stream_fn=_stream_fn, tokenizer=tok)
    assert receipt["status"] == "verified"
    n = receipt["N"]
    assert receipt["fresh"]["hi_latn"]["tokens"] == receipt["fresh"]["en"]["tokens"] == n
    assert C.EXPOSURE_MIN_TOKENS <= n <= C.EXPOSURE_MAX_TOKENS
    # Fresh documents never repeat a consumed (pool, held-out, prefix) row.
    flat, off = data.read_docs(tmp_path / "vol/data/fresh/hi_latn")
    fresh = {tuple(flat[a + 1:b - 1]) for a, b in zip(off[:-1], off[1:])}
    pf, po = data.read_docs(tmp_path / "vol/data/hi_latn/train")
    assert not fresh & {tuple(pf[a + 1:b - 1]) for a, b in zip(po[:-1], po[1:])}
    bad = json.loads(json.dumps(manifest))
    bad["files"]["data/sw/train.bin"] = "0" * 64
    with pytest.raises(ValueError, match="differs from the D snapshot"):
        X.prepare(tmp_path / "vol2", bad, held, log=lambda *_: None, stream_fn=_stream_fn, tokenizer=tok)


T = 3000


@pytest.fixture()
def tiny_exposure(monkeypatch):
    tr = C.TrainCfg(lr=1e-3, seq_len=64, global_batch_tokens=64 * 4, micro_batch=4)
    for name in C.EXPOSURE_PHASES:
        monkeypatch.setitem(C.PHASES, name, C.Phase(name, "tiny", ("P2_A", "P2_R"), (0, 1), 1, T, train=tr,
                                                    sample=C.SampleCfg(max_new_tokens=24)))


def _setup(root):
    tok = CharTokenizer()
    for i, lang in enumerate(C.LANGS):
        data.prepare_language(lang, root, tok, pool_tokens=C.real_slice_tokens(lang, T) * 4 + 500,
                              heldout_docs=12, prefix_docs=30, stream=fake_texts(3000, seed=i, words=20),
                              log=lambda *_: None)
    bb = {l: {"passages": ["abc"], "questions": []} for l in C.LANGS}
    (root / "data" / "belebele.json").write_text(json.dumps(bb))
    for j, lang in enumerate(("hi_latn", "en")):
        docs = [np.array([1] + tok([t])["input_ids"][0] + [2], dtype=np.uint32)
                for t in fake_texts(30, seed=50 + j, words=40)]
        docs, _ = X.trim(docs, 2000)
        X.write_fresh(root, lang, docs, {})
    return tok


def test_pre_exposure_then_native_generation_one(tmp_path, tiny_exposure, monkeypatch):
    tok = _setup(tmp_path)
    models = {}
    from transformers import LlamaForCausalLM
    monkeypatch.setattr(LlamaForCausalLM, "save_pretrained", lambda self, p, **k: models.__setitem__(str(p), self))
    tok.save_pretrained = lambda p: None

    def load_model(path):
        return tiny_model() if path == "tiny" else models[str(path)]

    def sampler(ckpt, root_, d, budgets, seed, g, cfg):
        sample.produce(sample.hf_generate(models[str(ckpt)].eval(), cfg, eos=2), root_, d, budgets, seed, g, cfg,
                       eos=2, log=lambda *_: None)

    kw = dict(device="cpu", log=lambda *_: None, load_model=load_model, load_tok=lambda _: tok, sampler=sampler,
              base="tiny")
    steps = {}
    for phase in C.EXPOSURE_PHASES:
        out = X.run_stage(tmp_path, phase, "pre_g0", 0, **kw)
        pre = X.pre_dir(tmp_path, phase, 0)
        assert out["pre"]["lang"] == C.EXPOSURE_PHASES[phase] and (pre / "eval.json").exists()
        assert "belebele" not in json.loads((pre / "eval.json").read_text())["en"]
        steps[phase] = out["pre"]["train"]["steps"]
        assert [r["gen"] for r in out["records"]] == [0]
        assert out["records"][0]["init"] == str(pre / "ckpt")
        out = X.run_stage(tmp_path, phase, "a1r1", 0, **kw)
        assert [(r["arm"], r["gen"]) for r in out["records"]] == [("P2_A", 1), ("P2_R", 1)]
        assert all(r["init"] == str(pre / "ckpt") for r in out["records"])
        base = tmp_path / "runs" / phase / "tiny"
        assert all((base / c / "eval.json").exists() for c in ("gen0-default-s0", "P2_A-s0/gen1", "P2_R-s0/gen1"))
    assert len(set(steps.values())) == 1  # token-matched pre-exposure: identical optimizer steps
    with pytest.raises(ValueError, match="pre_g0 has not completed"):
        X.run_stage(tmp_path, "acl-exposure-p-v1", "a1r1", 1, **kw)


def test_base_override_only_for_exposure(tmp_path, tiny_exposure):
    with pytest.raises(ValueError, match="base override"):
        chain.run_cell(tmp_path, "acl-exposure-p-v1", "P2_A", 0, device="cpu", load_tok=lambda _: CharTokenizer())
    with pytest.raises(ValueError, match="base override"):
        chain.run_cell(tmp_path, "p2gate-native-v1", "P2_A", 0, device="cpu", load_tok=lambda _: CharTokenizer(),
                       base_override=tmp_path)
