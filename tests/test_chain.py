"""End-to-end CPU run of the smoke phase with a tiny model and fake data."""

import json

import pytest

from collapse import chain, data, sample
from collapse import config as C
from tests.fakes import CharTokenizer, fake_texts, tiny_model

T = 3000


@pytest.fixture()
def tiny_phase(monkeypatch):
    ph = C.Phase("t", "tiny", ("R", "A", "B", "C", "D", "S", "A_chained"), (0,), 2, T,
                 train=C.TrainCfg(lr=1e-3, seq_len=64, global_batch_tokens=64 * 4, micro_batch=4),
                 sample=C.SampleCfg(max_new_tokens=24))
    monkeypatch.setitem(C.PHASES, "t", ph)
    return ph


def setup_root(root):
    tok = CharTokenizer()
    for i, lang in enumerate(C.LANGS):
        data.prepare_language(lang, root, tok, pool_tokens=C.real_slice_tokens(lang, T) * 4 + 500,
                              heldout_docs=12, prefix_docs=30, stream=fake_texts(3000, seed=i, words=20),
                              log=lambda *_: None)
    bb = {lang: {"passages": ["abc"], "questions": [{"passage": "abc", "question": "q", "answers": list("abcd"),
                                                       "correct": 0}]} for lang in C.LANGS}
    (root / "data" / "belebele.json").write_text(json.dumps(bb))
    return tok


def run(root, arm, tok, models):
    def load_model(path):
        if path == "tiny":
            return tiny_model()
        return models[path]

    def save_hook(ckpt, *a):
        pass

    def sampler(ckpt, root_, d, budgets, seed, g, cfg):
        m = models[str(ckpt)].eval()
        sample.produce(sample.hf_generate(m, cfg, eos=2), root_, d, budgets, seed, g, cfg, eos=2,
                       log=lambda *_: None)

    return chain.run_cell(root, "t", arm, 0, device="cpu", load_model=load_model, load_tok=lambda _: tok,
                          sampler=sampler, log=lambda *_: None)


def test_all_arms_end_to_end(tmp_path, tiny_phase, monkeypatch):
    tok = setup_root(tmp_path)
    models = {}
    # Keep trained models in memory, keyed by checkpoint path, instead of reloading from disk.
    from transformers import LlamaForCausalLM
    monkeypatch.setattr(LlamaForCausalLM, "save_pretrained",
                        lambda self, p, **k: models.__setitem__(str(p), self))
    tok.save_pretrained = lambda p: None
    for arm in ("A", "R", "D", "C", "B", "S", "A_chained"):
        recs = run(tmp_path, arm, tok, models)
        assert [r["gen"] for r in recs] == [0, 1, 2]
    a2 = json.loads((tmp_path / "runs/t/tiny/A-s0/gen2/done.json").read_text())
    assert "synth_stats" not in a2  # last generation does not sample
    a1 = json.loads((tmp_path / "runs/t/tiny/A-s0/gen1/done.json").read_text())
    assert all(v["real_docs"] == 0 for v in a1["mix_counts"].values())
    d1 = json.loads((tmp_path / "runs/t/tiny/D-s0/gen1/done.json").read_text())
    assert set(d1["synth_stats"]) == {"en"}
    s0 = tmp_path / "runs/t/tiny/gen0-swap-s0/done.json"
    assert s0.exists()
    ch = json.loads((tmp_path / "runs/t/tiny/A_chained-s0/gen1/done.json").read_text())
    assert ch["init"].endswith("gen0-default-s0/ckpt")
    # Resume: a second call recomputes nothing.
    recs = run(tmp_path, "A", tok, models)
    assert [r["total_s"] for r in recs] == [json.loads((p / "done.json").read_text())["total_s"]
                                            for p in [tmp_path / "runs/t/tiny/gen0-default-s0",
                                                      tmp_path / "runs/t/tiny/A-s0/gen1",
                                                      tmp_path / "runs/t/tiny/A-s0/gen2"]]


def test_later_phase_extends_earlier_cells(tmp_path, monkeypatch):
    tok = setup_root(tmp_path)
    tr = C.TrainCfg(lr=1e-3, seq_len=64, global_batch_tokens=64 * 4, micro_batch=4)
    sc = C.SampleCfg(max_new_tokens=24)
    monkeypatch.setitem(C.PHASES, "t", C.Phase("t", "tiny", ("A",), (0,), 1, T, train=tr, sample=sc, run="shared"))
    models = {}
    from transformers import LlamaForCausalLM
    monkeypatch.setattr(LlamaForCausalLM, "save_pretrained", lambda self, p, **k: models.__setitem__(str(p), self))
    tok.save_pretrained = lambda p: None
    run(tmp_path, "A", tok, models)
    g1 = tmp_path / "runs/shared/tiny/A-s0/gen1"
    assert (g1 / "train.json").exists() and not (g1 / "synth_hi.npz").exists()  # last gen: no samples
    first_train = json.loads((g1 / "train.json").read_text())["train_s"]
    monkeypatch.setitem(C.PHASES, "t", C.Phase("t", "tiny", ("A",), (0,), 2, T, train=tr, sample=sc, run="shared"))
    run(tmp_path, "A", tok, models)
    assert (g1 / "synth_hi.npz").exists() and (g1 / "samples_hi.jsonl").exists()
    assert json.loads((g1 / "train.json").read_text())["train_s"] == first_train  # not retrained
    assert (tmp_path / "runs/shared/tiny/A-s0/gen2/done.json").exists()
