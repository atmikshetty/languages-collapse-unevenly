"""Addendum H: prep reproduces F's pools and adds hi/sw at exactly N, new phases run F's stages."""

import json
from pathlib import Path

import numpy as np
import pytest

from collapse import data, exposure as X, exposure_h as H, sample
from collapse import config as C
from tests.fakes import CharTokenizer, fake_texts, tiny_model
from tests.test_exposure import _manifest, _small_prep, _stream_fn

REPO = Path(__file__).resolve().parents[1]


def _stream_h(lang, rev, split="train", shuffle=True):
    """F's fake streams, with longer hi and sw train streams (F's prefix unchanged) so their fresh pools reach N."""
    if lang in ("hi", "sw") and split == "train":
        return iter(fake_texts(1600, seed=C.LANGS.index(lang), words=40))
    return _stream_fn(lang, rev, split, shuffle)


def _pool_docs(path):
    flat, off = data.read_docs(path)
    return {tuple(flat[a + 1:b - 1]) for a, b in zip(off[:-1], off[1:])}


def test_prepare_reproduces_f_and_adds_hi_sw(tmp_path, monkeypatch):
    _small_prep(monkeypatch)
    tok = CharTokenizer()
    ref = tmp_path / "ref"
    for lang in C.LANGS:
        data.prepare_language(lang, ref, tok, stream=_stream_fn(lang, "r"))
    manifest, held = _manifest(ref), {l: [] for l in C.LANGS}
    f = X.prepare(tmp_path / "f", manifest, held, log=lambda *_: None, stream_fn=_stream_fn, tokenizer=tok)
    n, f_sha = f["N"], {**f["fresh"]["hi_latn"]["sha256"], **f["fresh"]["en"]["sha256"]}
    r = H.prepare(tmp_path / "h", manifest, held, log=lambda *_: None, stream_fn=_stream_h, tokenizer=tok, n=n,
                  f_fresh=f_sha)
    assert r["status"] == "verified" and r["f_pools_identical"]
    assert {l: r["fresh"][l]["tokens"] for l in ("en", "hi_latn", "hi", "sw")} == dict.fromkeys(
        ("en", "hi_latn", "hi", "sw"), n)
    for lang in ("hi", "sw"):  # fresh documents never repeat a consumed pool document
        assert not _pool_docs(tmp_path / f"h/data/fresh/{lang}") & _pool_docs(tmp_path / f"h/data/{lang}/train")
    saved = json.loads((tmp_path / "h/data/fresh/prep_receipt.json").read_text())
    assert saved["status"] == "verified"
    with pytest.raises(ValueError, match="differ from F's"):
        H.prepare(tmp_path / "h2", manifest, held, log=lambda *_: None, stream_fn=_stream_h, tokenizer=tok, n=n,
                  f_fresh={**f_sha, "en.bin": "0" * 64})
    with pytest.raises(ValueError, match="not F's"):
        H.prepare(tmp_path / "h3", manifest, held, log=lambda *_: None, stream_fn=_stream_h, tokenizer=tok,
                  n=n - 1, f_fresh=f_sha)


T = 3000


@pytest.fixture()
def tiny_h(monkeypatch):
    tr = C.TrainCfg(lr=1e-3, seq_len=64, global_batch_tokens=64 * 4, micro_batch=4)
    for name in C.EXPOSURE_ALL_PHASES:
        monkeypatch.setitem(C.PHASES, name, C.Phase(name, "tiny", ("P2_A", "P2_R"), (0, 1), 1, T, train=tr,
                                                    sample=C.SampleCfg(max_new_tokens=24)))


def test_h_phases_run_f_stages_token_matched(tmp_path, tiny_h, monkeypatch):
    tok = CharTokenizer()
    for i, lang in enumerate(C.LANGS):
        data.prepare_language(lang, tmp_path, tok, pool_tokens=C.real_slice_tokens(lang, T) * 4 + 500,
                              heldout_docs=12, prefix_docs=30, stream=fake_texts(3000, seed=i, words=20),
                              log=lambda *_: None)
    (tmp_path / "data" / "belebele.json").write_text(json.dumps({l: {"passages": ["abc"], "questions": []}
                                                                 for l in C.LANGS}))
    for j, lang in enumerate(("hi_latn", "en", "hi")):  # no sw pool: P_hi must not need it
        docs = [np.array([1] + tok([t])["input_ids"][0] + [2], dtype=np.uint32)
                for t in fake_texts(30, seed=50 + j, words=40)]
        X.write_fresh(tmp_path, lang, X.trim(docs, 2000)[0], {})
    models = {}
    from transformers import LlamaForCausalLM
    monkeypatch.setattr(LlamaForCausalLM, "save_pretrained", lambda self, p, **k: models.__setitem__(str(p), self))
    tok.save_pretrained = lambda p: None

    def sampler(ckpt, root_, d, budgets, seed, g, cfg):
        sample.produce(sample.hf_generate(models[str(ckpt)].eval(), cfg, eos=2), root_, d, budgets, seed, g, cfg,
                       eos=2, log=lambda *_: None)

    kw = dict(device="cpu", log=lambda *_: None, load_tok=lambda _: tok, sampler=sampler, base="tiny",
              load_model=lambda p: tiny_model() if p == "tiny" else models[str(p)])
    steps = {}
    for phase in ("acl-exposure-phi-v1", "acl-exposure-c-v1"):
        out = X.run_stage(tmp_path, phase, "pre_g0", 1, **kw)
        steps[phase] = out["pre"]["train"]["steps"]
        assert out["pre"]["lang"] == C.EXPOSURE_ALL_PHASES[phase]
        out = X.run_stage(tmp_path, phase, "a1r1", 1, **kw)
        assert [(r["arm"], r["gen"]) for r in out["records"]] == [("P2_A", 1), ("P2_R", 1)]
    assert X.pre_dir(tmp_path, "acl-exposure-phi-v1", 1).name == "pre-hi-s1"
    assert len(set(steps.values())) == 1
    with pytest.raises(FileNotFoundError):  # P_sw needs its own pool
        X.run_stage(tmp_path, "acl-exposure-psw-v1", "pre_g0", 0, **kw)


def test_f_phase_set_unchanged():
    assert C.EXPOSURE_PHASES == {"acl-exposure-p-v1": "hi_latn", "acl-exposure-c-v1": "en"}
    assert set(C.EXPOSURE_ALL_PHASES) == set(H.CONDITIONS.values())


def test_f_receipt_constants_match_local_receipt():
    r = json.loads((REPO / "results/audit/acl/exposure/receipts/prep_receipt.json")
                   .read_text())
    assert r["N"] == H.N_F
    assert {**r["fresh"]["hi_latn"]["sha256"], **r["fresh"]["en"]["sha256"]} == H.F_FRESH_SHA256
