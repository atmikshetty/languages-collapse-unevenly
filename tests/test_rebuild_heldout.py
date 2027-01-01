import importlib.util
from pathlib import Path

import numpy as np

from collapse import data
from tests.fakes import CharTokenizer, fake_texts

_spec = importlib.util.spec_from_file_location(
    "rebuild_heldout", Path(__file__).resolve().parent.parent / "scripts" / "rebuild_heldout.py")
rh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rh)


def _texts():
    # Mix short (<64 token) docs, long docs (>1024 and >4096 tokens) and normal ones.
    t = fake_texts(300, words=40)
    for i in range(0, 300, 7):
        t[i] = "x" * 20  # skipped by the filter
    t[3] = "y" * 1500
    t[11] = "z" * 5000
    return t


def test_collect_matches_prepare_language(tmp_path):
    tok = CharTokenizer()
    texts = _texts()
    held, consumed, skipped = rh.collect(iter(texts), tok, heldout_docs=50)
    assert len(held) == 50 and skipped > 0
    data.prepare_language("sw", tmp_path, tok, pool_tokens=1, heldout_docs=50, prefix_docs=1,
                          stream=texts, log=lambda *_: None)
    flat, off = data.read_docs(tmp_path / "data" / "sw" / "heldout")
    for i, h in enumerate(held):
        assert np.array_equal(flat[off[i]:off[i + 1]], h["doc"])
    assert rh.crosscheck_prepare_language("sw", consumed, tok, held)["identical_token_ids"]


def test_doc_stats_lengths():
    tok = CharTokenizer()

    class OffsetTok(CharTokenizer):
        all_special_ids = [0, 1, 2]

        def __call__(self, texts, add_special_tokens=False, return_offsets_mapping=False):
            out = super().__call__(texts, add_special_tokens)
            if return_offsets_mapping:
                out["offset_mapping"] = [[(i, i + 1) for i in range(len(t))] for t in texts]
            return out

    tok = OffsetTok()
    held, _, _ = rh.collect(iter(_texts()), tok, heldout_docs=20)
    s = rh.doc_stats(held, tok)
    assert np.array_equal(s["n_targets"], s["stored_len"] - 1)
    long_ = s["full_len"] == 1500
    capped = s["full_len"] == 5000
    assert long_.sum() == 1 and capped.sum() == 1
    assert not s["ends_with_eos"][long_ | capped].any() and s["ends_with_eos"][~(long_ | capped)].all()
    assert s["hit_max_doc_cap"][capped].all() and not s["hit_max_doc_cap"][~capped].any()
    assert (s["n_targets"][long_ | capped] == 1023).all()
    assert (s["n_targets"][~(long_ | capped)] == s["full_len"][~(long_ | capped)] + 1).all()
    assert (s["n_bytes_source"][long_] == 1023).all()
