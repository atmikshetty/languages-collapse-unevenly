"""Addendum J: registered phase and pins, probe and plan rules, stage order on a tiny CPU run."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from collapse import data, sample
from collapse import config as C
from collapse import qwen3b as J
from tests.fakes import CharTokenizer, fake_texts, tiny_model

REPO = Path(__file__).resolve().parents[1]
T = 3000


def test_registered_phase_is_e_at_generation_1_with_e_lr():
    j, e = C.PHASES[C.QWEN3B_PHASE], C.PHASES[C.QWEN_PHASE]
    assert (j.model, j.arms, j.seeds, j.generations, j.tokens_per_gen) == ("qwen2.5-3b", ("A", "R"), (0, 1, 2),
                                                                          1, 30_000_000)
    assert C.MODEL_REGISTRY[j.model] == "Qwen/Qwen2.5-3B" and C.QWEN3B_REVISION.startswith("3aab1f19")
    assert j.train == e.train and j.train.lr == 2e-5 and not j.train.grad_ckpt and j.train.micro_batch == 8
    assert j.sample == e.sample and j.sample.engines == 1 and j.sample.max_new_tokens == 512
    assert j.run_name == C.QWEN3B_PHASE and not j.gen0_source


def test_base_blobs_share_e_tokenizer_and_pins():
    src = (REPO / "scripts/freeze_acl_snapshot.py").read_text()  # E's pinned 1.5B blob IDs
    for name, blob in J.BLOBS.items():
        assert (blob in src) == (name not in ("config.json", "model.safetensors.index.json")), name
    assert 0 < sum(size for size, _ in J.SHARDS.values()) - 2 * J.N_PARAMS < 1_000_000  # bf16 + headers
    assert len(J.BASE_FILES) == 9 and J.LICENSE["license_name"] == "qwen-research"


def test_e_snapshot_maps_51_byte_checked_pool_files():
    e = json.loads((REPO / "results/audit/acl/acl-qwen-v1.snapshot.json").read_text())
    mapped = J.e_pool_hashes(e)
    assert len(mapped) == 51 and all(k.startswith("families/qwen2.5-3b/data/") for k in mapped)
    assert mapped["families/qwen2.5-3b/data/sw/train.bin"] == e["files"]["families/qwen2.5-1.5b/data/sw/train.bin"]


def test_plan_rules():
    def cand(name, peak=60.0, tps=7000.0, **kw):
        c = {"name": name, "error": None, "steps": J.PROBE_STEPS, "micro_batch": J.PLANS[name]["micro_batch"],
             "peak_reserved_gib": peak, "tok_per_s": tps, **kw}
        c["passed"] = J.candidate_passed(c)
        return c

    cs = [cand("C1", peak=75.0, tps=9000), cand("C2", tps=6000), cand("C3", tps=6500)]
    assert [c["passed"] for c in cs] == [False, True, True] and J.choose_plan(cs)["name"] == "C3"
    assert not cand("C1", micro_batch=1)["passed"]  # OOM fallback halved the micro-batch
    assert not cand("C3", error="OutOfMemoryError: x")["passed"]
    assert J.choose_plan([cand("C1", error="x")]) is None
    assert J.check_plan({"name": "C3", "grad_ckpt": True, "micro_batch": 8, "tok_per_s": 1})
    for bad in ({"name": "C3", "grad_ckpt": False, "micro_batch": 8}, {"name": "C9"},
                {"name": "C1", "grad_ckpt": False, "micro_batch": 4}):
        with pytest.raises(ValueError):
            J.check_plan(bad)


def test_apply_plan_changes_only_memory_fields(monkeypatch):
    monkeypatch.setitem(C.PHASES, C.QWEN3B_PHASE, C.PHASES[C.QWEN3B_PHASE])
    reg = C.PHASES[C.QWEN3B_PHASE]
    new = J.apply_plan({"name": "C3", "grad_ckpt": True, "micro_batch": 8})
    assert new.train == replace(reg.train, grad_ckpt=True, micro_batch=8) and new.sample == reg.sample
    assert C.PHASES[C.QWEN3B_PHASE] is new
    again = J.apply_plan({"name": "C2", "grad_ckpt": False, "micro_batch": 1})
    assert again.train == replace(reg.train, micro_batch=1)


# ------------------------------------------------------------------ tiny end-to-end probe and stage order


@pytest.fixture()
def tiny(monkeypatch, tmp_path):
    ph = replace(C.PHASES[C.QWEN3B_PHASE], model="tinyq", tokens_per_gen=T,
                 train=C.TrainCfg(lr=1e-3, seq_len=64, global_batch_tokens=64 * 8, micro_batch=4),
                 sample=C.SampleCfg(max_new_tokens=24))
    monkeypatch.setitem(C.PHASES, C.QWEN3B_PHASE, ph)
    monkeypatch.setattr(J, "FAMILY", Path("families/tinyq"))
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


def test_probe_runs_every_candidate_and_discards_outputs(tiny, monkeypatch):
    root, kw, _ = tiny
    ph = C.PHASES[C.QWEN3B_PHASE]
    monkeypatch.setitem(C.PHASES, C.QWEN3B_PHASE,
                        replace(ph, train=replace(ph.train, seq_len=16, global_batch_tokens=16 * 8)))
    cfg = C.PHASES[C.QWEN3B_PHASE].train
    rows = J.PROBE_STEPS * (cfg.global_batch_tokens // cfg.seq_len)
    docs = J.probe_docs(root / "families/tinyq", rows, cfg.seq_len)
    out = J.probe(root, device="cpu", load_model=lambda p: tiny_model(), log=lambda *_: None, docs=docs)
    assert [c["name"] for c in out["candidates"]] == ["C1", "C2", "C3"]
    assert all(c["steps"] == J.PROBE_STEPS and c["error"] is None for c in out["candidates"])
    assert [c["micro_batch"] for c in out["candidates"]] == [2, 1, 8]
    assert all(c["passed"] for c in out["candidates"])  # CPU: peak memory recorded as 0
    assert out["chosen"]["name"] in J.PLANS
    assert not (root / "runs").exists()


def test_stage_order_with_plan(tiny):
    root, kw, base = tiny
    plan = {"name": "C3", "grad_ckpt": True, "micro_batch": 8, "tok_per_s": 1.0}
    run = root / "runs" / C.QWEN3B_PHASE / "tinyq"
    r = J.run_stage(root, "r1", 0, plan, **kw)["records"]
    assert [x["gen"] for x in r] == [1] and not (run / "gen0-default-s0").exists()
    t = json.loads((run / "R-s0/gen1/train.json").read_text())
    assert t["init"] == base and t["train_cfg"]["grad_ckpt"] and t["train_cfg"]["micro_batch"] == 8
    assert t["train_cfg"]["lr"] == 1e-3 and t["train"]["micro_batch"] == 8
    with pytest.raises(ValueError, match="generation 0"):
        J.run_stage(root, "a1", 0, plan, **kw)
    out = J.run_stage(root, "g0", 0, plan, **kw)
    assert [x["gen"] for x in out["records"]] == [0] and out["vllm_finish"]["stop"] == 3
    a = J.run_stage(root, "a1", 0, plan, **kw)["records"]
    assert [x["gen"] for x in a] == [1]
    t = json.loads((run / "A-s0/gen1/train.json").read_text())
    assert t["init"] == base and all(v["real_docs"] == 0 for v in t["mix_counts"].values())
    assert t["train_cfg"] == asdict(C.PHASES[C.QWEN3B_PHASE].train)
    with pytest.raises(ValueError):
        J.run_stage(root, "r1", 0, {"name": "C3", "grad_ckpt": True, "micro_batch": 4}, **kw)
    for stage in ("g0", "r1", "a1"):
        with pytest.raises(ValueError):
            J.run_stage(root, stage, 3, plan, **kw)


def test_r1_alone_equals_r1_after_g0_under_same_plan(tiny):
    """The memory plan does not change which data or seed R1 uses (micro-batch only changes summation order)."""
    from collapse import chain

    root, kw, _ = tiny
    plan = {"name": "C2", "grad_ckpt": False, "micro_batch": 1}
    r = J.run_stage(root, "r1", 1, plan, **kw)["records"][0]
    again = chain.run_cell(root, C.QWEN3B_PHASE, "R", 1, max_gen=1, **kw)
    assert again[0]["total_s"] == r["total_s"] and again[0]["mix_counts"] == r["mix_counts"]
