"""Addendum G: registered phase, E-snapshot mapping, stage order on a tiny CPU run."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from collapse import chain, data, sample
from collapse import config as C
from collapse import qwen05 as G
from tests.fakes import CharTokenizer, fake_texts, tiny_model

REPO = Path(__file__).resolve().parents[1]
T = 3000


def test_registered_phase_is_e_at_generation_1_with_lr_3e5():
    g, e = C.PHASES[C.QWEN05_PHASE], C.PHASES[C.QWEN_PHASE]
    assert (g.model, g.arms, g.seeds, g.generations, g.tokens_per_gen) == ("qwen2.5-0.5b", ("A", "R"), (0, 1, 2),
                                                                          1, 30_000_000)
    assert C.MODEL_REGISTRY[g.model] == "Qwen/Qwen2.5-0.5B"
    assert g.train == replace(e.train, lr=3e-5) and e.train.lr == 2e-5
    assert g.sample == e.sample and g.sample.engines == 1 and g.sample.max_new_tokens == 512
    assert g.sample.temperature == g.sample.top_p == 1.0 and g.sample.close_capped
    assert g.run_name == C.QWEN05_PHASE and not g.gen0_source


def test_e_snapshot_maps_51_byte_checked_pool_files():
    e = json.loads((REPO / "results/audit/acl/acl-qwen-v1.snapshot.json").read_text())
    mapped = G.e_pool_hashes(e)
    assert len(mapped) == 51
    assert all(k.startswith("families/qwen2.5-0.5b/data/") for k in mapped)
    assert not any(k.endswith(G.CONTENT_CHECKED) for k in mapped)
    assert mapped["families/qwen2.5-0.5b/data/en/train.bin"] == e["files"]["families/qwen2.5-1.5b/data/en/train.bin"]
    # Belebele is the same artifact in D, E and G.
    d = json.loads((REPO / "results/audit/acl/acl-r30matched-v1.snapshot.json").read_text())
    assert mapped["families/qwen2.5-0.5b/data/belebele.json"] == d["files"]["data/belebele.json"]


def test_e_evaluated_units_match_original_heldout_membership():
    ev = json.loads((REPO / "results/runs/acl-qwen-v1/qwen2.5-1.5b/gen0-default-s0/eval.json").read_text())
    for lang in C.LANGS:
        u = ev[lang]["heldout_units"]
        with np.load(REPO / "results/heldout" / f"{lang}.npz") as z:
            for k in ("text_sha1", "tail", "stream_index"):
                assert u[k] == z[k].tolist()
        assert len(u["shared_tail_bytes"]) == sum(u["tail"]) == 100


def test_base_blobs_share_e_tokenizer():
    src = (REPO / "scripts/freeze_acl_snapshot.py").read_text()  # E's pinned 1.5B blob IDs
    for name, blob in G.BLOBS.items():
        assert (blob in src) == (name != "config.json"), name


# ------------------------------------------------------------------ tiny end-to-end stage order


@pytest.fixture()
def tiny(monkeypatch, tmp_path):
    ph = replace(C.PHASES[C.QWEN05_PHASE], model="tinyq", tokens_per_gen=T,
                 train=C.TrainCfg(lr=1e-3, seq_len=64, global_batch_tokens=64 * 4, micro_batch=4),
                 sample=C.SampleCfg(max_new_tokens=24))
    monkeypatch.setitem(C.PHASES, C.QWEN05_PHASE, ph)
    tok = CharTokenizer()
    fam = tmp_path / "families" / "tinyq"
    for i, lang in enumerate(C.LANGS):
        data.prepare_language(lang, fam, tok, pool_tokens=C.real_slice_tokens(lang, T) * 3 + 500,
                              heldout_docs=12, prefix_docs=30, stream=fake_texts(3000, seed=i, words=20),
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
        (d / "vllm_finish.json").write_text(json.dumps({"stop": 3, "length": 2}))

    kw = dict(device="cpu", load_model=load_model, load_tok=lambda _: tok, sampler=sampler, log=lambda *_: None)
    return tmp_path, kw, base


def test_stage_order_r1_alone_then_g0_then_a1(tiny):
    root, kw, base = tiny
    run = root / "runs" / C.QWEN05_PHASE / "tinyq"
    r = G.run_stage(root, "r1", 1, **kw)["records"]
    assert [x["gen"] for x in r] == [1] and not (run / "gen0-default-s1").exists()
    t = json.loads((run / "R-s1/gen1/train.json").read_text())
    assert t["init"] == base and all(v["real_docs"] == v["docs"] for v in t["mix_counts"].values())
    assert t["train_cfg"] == asdict(C.PHASES[C.QWEN05_PHASE].train)
    with pytest.raises(ValueError, match="generation 0"):
        G.run_stage(root, "a1", 1, **kw)
    out = G.run_stage(root, "g0", 1, **kw)
    assert [x["gen"] for x in out["records"]] == [0] and out["vllm_finish"]["stop"] == 3
    assert {f"synth_{l}.npz" for l in C.LANGS} <= {p.name for p in (run / "gen0-default-s1").iterdir()}
    a = G.run_stage(root, "a1", 1, **kw)["records"]
    assert [x["gen"] for x in a] == [1]
    t = json.loads((run / "A-s1/gen1/train.json").read_text())
    assert t["init"] == base and all(v["real_docs"] == 0 for v in t["mix_counts"].values())
    assert not (run / "A-s1/gen1/synth_en.npz").exists()  # last generation does not sample
    # The R1 computed alone equals R1 computed after generation 0 (same mix and training seed).
    r_again = chain.run_cell(root, C.QWEN05_PHASE, "R", 1, max_gen=1, **kw)
    assert [x["gen"] for x in r_again] == [1] and r_again[0]["total_s"] == r[0]["total_s"]
    for stage in ("g0", "r1", "a1"):
        with pytest.raises(ValueError):
            G.run_stage(root, stage, 3, **kw)


def test_family_identity_is_checked(tiny):
    root, kw, _ = tiny
    p = root / "families/tinyq/data/sw/family.json"
    p.write_text(json.dumps({"revision": C.QWEN_REVISION, "model_id": "Qwen/Qwen2.5-0.5B", "eos_id": 2}))
    with pytest.raises(ValueError, match="unexpected family data"):
        G.run_stage(root, "r1", 0, **kw)


# ------------------------------------------------------------------ CPU prep replay and E checks


def _pq():
    import importlib.util

    spec = importlib.util.spec_from_file_location("prepare_qwen", REPO / "scripts/prepare_qwen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prep_root(root, monkeypatch, n_held=8):
    import functools
    import gzip
    import hashlib

    tok = CharTokenizer()
    tok.all_special_ids = [0, 1, 2]
    original = data.prepare_language
    monkeypatch.setattr(data, "prepare_language",
                        functools.partial(original, heldout_docs=n_held, prefix_docs=20))
    monkeypatch.setattr(C, "real_slice_tokens", lambda lang, *a, **k: 300)
    monkeypatch.setattr(C, "PREFIX_DOCS", 20)
    inputs = {}
    for i, lang in enumerate(C.LANGS):
        texts = fake_texts(600, seed=10 + i, words=30)
        spool = root / "source-replay" / f"{lang}.jsonl.gz"
        spool.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(spool, "wt", encoding="utf8") as f:
            f.writelines(json.dumps(t) + "\n" for t in texts)
        src = C.SOURCES[lang]
        (spool.parent / f"{lang}.json").write_text(json.dumps({
            "dataset": src.dataset, "config": src.config, "revision": "rev", "shuffle_seed": 1234,
            "shuffle_buffer": 10000, "sha256": G.sha256(spool)}))
        idx = np.arange(1, 2 * n_held + 1, 2)
        inputs[lang] = {"revision": "rev", "original": {
            "stream_index": idx, "text_sha1": np.array([hashlib.sha1(texts[j].encode()).hexdigest() for j in idx]),
            "tail": np.array([j % 3 == 0 for j in range(n_held)])}}
    G.prepare_pools(root, inputs, tok, tok, _pq(), log=lambda *_: None)
    (root / G.FAMILY / "data/belebele.json").write_text("{}")


def _as_e(root):
    """Turn one prepared root into 'E evidence' (snapshot, evaluated units, audit) for another."""
    files = {}
    for p in (root / G.FAMILY / "data").rglob("*"):
        if p.is_file():
            files[str(G.E_FAMILY / p.relative_to(root / G.FAMILY))] = G.sha256(p)
    units, audit = {}, {}
    for lang in C.LANGS:
        d = root / G.FAMILY / "data" / lang
        with np.load(d / "heldout_units.npz") as z:
            units[lang] = {k: z[k].tolist() for k in z.files}
        audit[lang] = json.loads((d / "family.json").read_text())
        audit[lang].pop("prepared_sha256")
    return {"files": files}, units, audit


def test_prep_replay_is_checked_against_e(tmp_path, monkeypatch):
    import time as _time

    a, b = tmp_path / "a", tmp_path / "b"
    _prep_root(a, monkeypatch)
    e_manifest, e_units, e_audit = _as_e(a)
    _time.sleep(2)  # a different zip timestamp in heldout_units.npz must not matter
    _prep_root(b, monkeypatch)
    rep = G.check_pools(b, e_manifest, e_units, e_audit)
    assert len(rep["byte_equal"]) == 51 and all(rep["byte_equal"].values())
    assert all(rep["units_equal"].values()) and all(rep["summary_equal"].values())
    fam = json.loads((b / G.FAMILY / "data/en/family.json").read_text())
    assert fam["model_id"] == "Qwen/Qwen2.5-1.5B" and fam["revision"] == C.QWEN_REVISION
    (b / G.FAMILY / "base").mkdir(parents=True)
    for n in G.BASE_FILES:
        (b / G.FAMILY / "base" / n).write_text(n)
    snap = G.snapshot_files(b)
    assert len(snap) == 7 + 61 and set(e_manifest["files"]) == {k.replace("0.5b", "1.5b") for k in snap
                                                                   if "/data/" in k}
    # Any changed byte-checked file, held-out window or summary stops G before GPU time.
    p = b / G.FAMILY / "data/sw/train.bin"
    p.write_bytes(p.read_bytes()[:-4] + b"\0\0\0\0")
    with pytest.raises(ValueError, match="differs from E's snapshot"):
        G.check_pools(b, e_manifest, e_units, e_audit)
    bad_units = {**e_units, "hi": {**e_units["hi"], "n_bytes": [x + 1 for x in e_units["hi"]["n_bytes"]]}}
    c = tmp_path / "c"
    _prep_root(c, monkeypatch)
    with pytest.raises(ValueError, match="held-out windows"):
        G.check_pools(c, e_manifest, bad_units, e_audit)
    with pytest.raises(ValueError, match="summary"):
        G.check_pools(c, e_manifest, e_units, {**e_audit, "bn": {**e_audit["bn"], "documents": 7}})
