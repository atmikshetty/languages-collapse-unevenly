"""Addendum I: registered phase, stage graph on a tiny CPU run, pool extension, and copying in G's cells."""

import gzip
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from collapse import chain, data, mix, sample
from collapse import config as C
from collapse import qwen05 as G
from collapse import qwen05_long as I
from tests.fakes import CharTokenizer, fake_texts, tiny_model
from tests.test_qwen05 import _prep_root, _pq

REPO = Path(__file__).resolve().parents[1]
T = 3000


def test_registered_phase_is_g_through_generation_5():
    i, g = C.PHASES[C.QWEN05LONG_PHASE], C.PHASES[C.QWEN05_PHASE]
    assert (i.model, i.arms, i.seeds, i.tokens_per_gen) == (g.model, g.arms, g.seeds, g.tokens_per_gen)
    assert i.generations == 5 and g.generations == 1
    assert i.train == g.train and i.train.lr == 3e-5 and i.sample == g.sample and i.sample.engines == 1
    assert i.run_name == "acl-qwen05long-v1" != g.run_name
    assert I.POOL_SLICES == 6 and C.real_pool_tokens("sw") == 6 * C.real_slice_tokens("sw")


# ------------------------------------------------------------------ tiny end-to-end stage graph


@pytest.fixture()
def tiny(monkeypatch, tmp_path):
    ph = replace(C.PHASES[C.QWEN05LONG_PHASE], model="tinyq", tokens_per_gen=T,
                 train=C.TrainCfg(lr=1e-3, seq_len=64, global_batch_tokens=64 * 4, micro_batch=4),
                 sample=C.SampleCfg(max_new_tokens=24))
    monkeypatch.setitem(C.PHASES, C.QWEN05LONG_PHASE, ph)
    tok = CharTokenizer()
    fam = tmp_path / "families" / "tinyq"
    for i, lang in enumerate(C.LANGS):
        data.prepare_language(lang, fam, tok, pool_tokens=C.real_slice_tokens(lang, T) * 6 + 500,
                              heldout_docs=12, prefix_docs=30, stream=fake_texts(6000, seed=i, words=20),
                              log=lambda *_: None)
        d = fam / "data" / lang
        flat, off = data.read_docs(d / "heldout")
        tail = np.load(d / "heldout_tail.npy")
        docs = [flat[a:b] for a, b in zip(off[:-1], off[1:])]
        data.write_docs(d / "shared_tail", [np.asarray(x[:8]) for x, t in zip(docs, tail) if t])
        np.savez_compressed(d / "heldout_units.npz", n_bytes=np.full(len(docs), 10), tail=tail,
                            truncated=np.zeros(len(docs), bool), text_sha1=np.array(["x"] * len(docs)),
                            stream_index=np.arange(len(docs)), n_targets=np.array([len(x) - 1 for x in docs]),
                            shared_tail_bytes=np.full(int(tail.sum()), 8),
                            shared_tail_sha256=np.array(["y"] * int(tail.sum())))
        (d / "family.json").write_text(json.dumps({"revision": C.QWEN_REVISION, "model_id": "Qwen/Qwen2.5-1.5B",
                                                   "eos_id": 2}))
    bb = {lang: {"passages": ["abc"], "questions": [{"passage": "abc", "question": "q", "answers": list("abcd"),
                                                       "correct": 0}]} for lang in C.LANGS}
    (fam / "data" / "belebele.json").write_text(json.dumps(bb))
    models = {}
    from transformers import LlamaForCausalLM
    monkeypatch.setattr(LlamaForCausalLM, "save_pretrained", lambda self, p, **k: models.__setitem__(str(p), self))
    tok.save_pretrained = lambda p: None
    base = str(fam / "base")

    def load_model(path):
        return tiny_model() if path == base else models[path]

    def sampler(ckpt, root_, d, budgets, seed, g, cfg):
        sample.produce(sample.hf_generate(models[str(ckpt)].eval(), cfg, eos=2), root_, d, budgets, seed, g, cfg,
                       eos=2, log=lambda *_: None)
        (d / "vllm_finish.json").write_text(json.dumps({"stop": 3, "length": 2, "gen": g}))

    kw = dict(device="cpu", load_model=load_model, load_tok=lambda _: tok, sampler=sampler, log=lambda *_: None)
    return tmp_path, kw, base, ph, monkeypatch


def _g_cells(root, kw, ph, monkeypatch, seed):
    """Stand-in for G's cells: generation 0 (sampled), A1 trained but not sampled, R1."""
    monkeypatch.setitem(C.PHASES, C.QWEN05LONG_PHASE, replace(ph, generations=1))
    chain.run_cell(root, C.QWEN05LONG_PHASE, "A", seed, max_gen=1, **kw)
    chain.run_cell(root, C.QWEN05LONG_PHASE, "R", seed, max_gen=1, **kw)
    monkeypatch.setitem(C.PHASES, C.QWEN05LONG_PHASE, ph)
    run = root / "runs" / C.QWEN05LONG_PHASE / "tinyq"
    (run / f"A-s{seed}/gen1/ckpt").mkdir(parents=True, exist_ok=True)
    (run / f"A-s{seed}/gen1/ckpt/model.safetensors").write_bytes(b"x")  # installed weights
    assert not (run / f"A-s{seed}/gen1/synth_en.npz").exists()
    return run


def test_stage_graph_continues_g_without_recomputing(tiny):
    root, kw, base, ph, mp = tiny
    with pytest.raises(ValueError, match="not installed"):
        I.run_stage(root, "s1", 1, **kw)
    for bad in (0, 6):
        with pytest.raises(ValueError, match="min_gen"):
            chain.run_cell(root, C.QWEN05LONG_PHASE, "R", 1, min_gen=bad, **kw)
    run = _g_cells(root, kw, ph, mp, 1)
    a1_train = (run / "A-s1/gen1/train.json").read_text()
    # R_g alone, out of order, from the base on legacy slice g.
    r4 = I.run_stage(root, "r4", 1, **kw)
    assert r4["gen"] == 4 and not (run / "R-s1/gen2").exists() and not (run / "R-s1/gen3").exists()
    t = json.loads((run / "R-s1/gen4/train.json").read_text())
    assert t["init"] == base and all(v["real_docs"] == v["docs"] for v in t["mix_counts"].values())
    for lang in C.LANGS:
        assert t["mix_counts"][lang]["docs"] <= len(mix.real_docs(root / "families/tinyq", lang, 4, T))
    with pytest.raises(ValueError, match="A1 has not completed"):
        I.run_stage(root, "a2", 1, **kw)
    s1 = I.run_stage(root, "s1", 1, **kw)
    assert s1["gen"] == 1 and s1["vllm_finish"]["gen"] == 1
    assert (run / "A-s1/gen1/train.json").read_text() == a1_train  # A1 was sampled, never retrained
    assert {f"synth_{l}.npz" for l in C.LANGS} <= {p.name for p in (run / "A-s1/gen1").iterdir()}
    with pytest.raises(ValueError, match="A2 has not completed"):
        I.run_stage(root, "a3", 1, **kw)
    for st in ("a2", "a3", "a4"):
        out = I.run_stage(root, st, 1, **kw)
        g = int(st[1])
        t = json.loads((run / f"A-s1/gen{g}/train.json").read_text())
        assert out["gen"] == g and t["init"] == base and all(v["real_docs"] == 0 for v in t["mix_counts"].values())
        assert (run / f"A-s1/gen{g}/synth_en.npz").exists()
    I.run_stage(root, "a5", 1, **kw)
    assert (run / "A-s1/gen5/eval.json").exists() and not (run / "A-s1/gen5/synth_en.npz").exists()
    # R_g alone equals R_g inside a sequential cell (same slice, mix RNG and training seed).
    seq = chain.run_cell(root, C.QWEN05LONG_PHASE, "R", 1, max_gen=5, **kw)
    by_gen = {r["gen"]: r for r in seq}
    assert by_gen[4]["total_s"] == r4["records"][0]["total_s"]  # reused, not recomputed
    assert by_gen[3]["mix_counts"] != by_gen[4]["mix_counts"] or by_gen[3]["train"] != by_gen[4]["train"]
    for bad in (("a6", 1), ("r1", 1), ("s1", 3)):
        with pytest.raises(ValueError):
            I.run_stage(root, *bad, **kw)


# ------------------------------------------------------------------ pool extension


def _ext_inputs():
    """The held-out manifest _prep_root registered (same fake streams)."""
    import hashlib

    inputs = {}
    for i, lang in enumerate(C.LANGS):
        texts = fake_texts(600, seed=10 + i, words=30)
        idx = np.arange(1, 17, 2)
        inputs[lang] = {"revision": "rev", "original": {
            "stream_index": idx, "text_sha1": np.array([hashlib.sha1(texts[j].encode()).hexdigest() for j in idx]),
            "tail": np.array([j % 3 == 0 for j in range(8)])}}
    return inputs


def test_extension_is_a_byte_prefix_extension(tmp_path, monkeypatch):
    root = tmp_path / "r"
    _prep_root(root, monkeypatch)  # G's three-slice replay (slice size 300)
    fam = root / I.FAMILY / "data"
    before = {lang: {n: G.sha256(fam / lang / n) for n in G.POOL_NAMES} for lang in C.LANGS}
    old = {lang: data.read_docs(fam / lang / "train") for lang in C.LANGS}
    tok = CharTokenizer()
    rep = I.extend_pools(root, _ext_inputs(), tok, _pq(), log=lambda *_: None)
    for lang in C.LANGS:
        flat, off = data.read_docs(fam / lang / "train")
        o_flat, o_off = old[lang]
        assert int(off[-1]) >= 6 * 300 and np.array_equal(off[:len(o_off)], o_off)
        assert np.array_equal(np.asarray(flat[:len(o_flat)]), np.asarray(o_flat))
        for g in range(3):
            assert data.slice_doc_range(off, g, 300) == data.slice_doc_range(o_off, g, 300)
        a, b = data.slice_doc_range(off, 5, 300)
        assert b > a
        after = {n: G.sha256(fam / lang / n) for n in G.POOL_NAMES}
        changed = {n for n in G.POOL_NAMES if after[n] != before[lang][n]}
        assert changed == {"train.bin", "train_offsets.npy"}  # everything else stays G's
        assert rep[lang]["six_slice_tokens"] >= 1800 and (fam / lang / "extension_I.json").exists()


def test_extension_refuses_a_short_source(tmp_path, monkeypatch):
    root = tmp_path / "r"
    _prep_root(root, monkeypatch)
    monkeypatch.setattr(C, "real_slice_tokens", lambda lang, *a, **k: 10**6)
    with pytest.raises(ValueError, match="six-slice pool short"):
        I.extend_pools(root, _ext_inputs(), CharTokenizer(), _pq(), log=lambda *_: None)
    # A replay that does not begin with G's pool (different source rows) is refused.
    monkeypatch.setattr(C, "real_slice_tokens", lambda lang, *a, **k: 300)
    p = root / I.FAMILY / "data/en/train.bin"
    p.write_bytes(b"\x07\0\0\0" + p.read_bytes()[4:])
    with pytest.raises(ValueError, match="does not begin with"):
        I.extend_pools(root, _ext_inputs(), CharTokenizer(), _pq(), log=lambda *_: None)


# ------------------------------------------------------------------ installing G's cells


def _safetensors(payload: bytes) -> bytes:
    header = b'{"__metadata__":{}}'
    return len(header).to_bytes(8, "little") + header + payload


def test_install_g_inputs_decodes_and_checks(tmp_path):
    from collapse.acl_checkpoint import _transform

    root = tmp_path
    base_w = root / I.FAMILY / "base/model.safetensors"
    base_w.parent.mkdir(parents=True)
    base_w.write_bytes(_safetensors(bytes(range(256)) * 8))
    trained = _safetensors(bytes(reversed(range(256))) * 8)
    g_prefix = "runs/acl-qwen05-v1/qwen2.5-0.5b/"
    hashes = {}
    for rel in I.g_input_files(0):
        src = root / I.INPUTS / rel
        src.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith("model.safetensors"):
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb") as z:
                for chunk in _transform(io.BytesIO(trained), base_w.open("rb")):
                    z.write(chunk)
            Path(str(src) + ".xor.gz").write_bytes(buf.getvalue())
            import hashlib
            hashes[g_prefix + rel] = hashlib.sha256(trained).hexdigest()
        else:
            src.write_text(rel)
            hashes[g_prefix + rel] = G.sha256(src)
    out = I.install_g_inputs(root, hashes, [0], log=lambda *_: None)
    dest = root / "runs/acl-qwen05long-v1/qwen2.5-0.5b/A-s0/gen1/ckpt/model.safetensors"
    assert dest.read_bytes() == trained and len(out) == len(I.g_input_files(0)) == 9 + 6
    bad = {**hashes, g_prefix + "R-s0/gen1/eval.json": "0" * 64}
    with pytest.raises(ValueError, match="differs from G's receipt"):
        I.install_g_inputs(root, bad, [0], log=lambda *_: None)
    bad = {**hashes, g_prefix + "A-s0/gen1/ckpt/model.safetensors": "0" * 64}
    with pytest.raises(ValueError, match="decoded A1 weights"):
        I.install_g_inputs(root, bad, [0], log=lambda *_: None)


def test_verify_inputs_scopes_installed_files_to_the_seed(tmp_path):
    (tmp_path / "families/qwen2.5-0.5b/base").mkdir(parents=True)
    (tmp_path / "families/qwen2.5-0.5b/base/model.safetensors").write_text("w")
    for s in (0, 1):
        p = tmp_path / f"runs/acl-qwen05long-v1/qwen2.5-0.5b/A-s{s}/gen1/train.json"
        p.parent.mkdir(parents=True)
        p.write_text(str(s))
    files = {str(p.relative_to(tmp_path)): G.sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    snap = {"phase": I.PHASE, "status": "verified", "files": files,
            "base": {"families/qwen2.5-0.5b/base/model.safetensors": G.WEIGHTS_SHA}}
    I.verify_inputs(tmp_path, snap, 0)
    (tmp_path / "runs/acl-qwen05long-v1/qwen2.5-0.5b/A-s1/gen1/train.json").write_text("changed")
    I.verify_inputs(tmp_path, snap, 0)  # another seed's file is not this stage's input
    with pytest.raises(ValueError, match="staged input changed"):
        I.verify_inputs(tmp_path, snap, 1)
    (tmp_path / "families/qwen2.5-0.5b/base/model.safetensors").write_text("v")
    with pytest.raises(ValueError, match="staged input changed"):
        I.verify_inputs(tmp_path, snap, 0)
