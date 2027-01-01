import json

import numpy as np

from collapse import data
from tests.fakes import CharTokenizer, fake_texts


def test_prepare_language_offline(tmp_path):
    tok = CharTokenizer()
    meta = data.prepare_language("sw", tmp_path, tok, pool_tokens=20_000, heldout_docs=20,
                                 prefix_docs=10, stream=fake_texts(400), log=lambda *_: None)
    assert meta["heldout_docs"] == 20 and meta["prefix_docs"] == 10
    assert meta["train_tokens"] >= 20_000
    flat, off = data.read_docs(tmp_path / "data" / "sw" / "train")
    assert off[-1] == len(flat) == meta["train_tokens"]
    assert flat[off[0]] == tok.bos_token_id and flat[off[1] - 1] == tok.eos_token_id
    assert np.load(tmp_path / "data" / "sw" / "prefix.npy").shape == (10, 33)
    assert np.load(tmp_path / "data" / "sw" / "heldout_tail.npy").sum() == 2
    assert json.loads((tmp_path / "data" / "sw" / "wordfreq.json").read_text())


def test_slice_doc_range_partitions():
    off = np.array([0, 10, 25, 30, 50, 61])
    assert data.slice_doc_range(off, 0, 25) == (0, 2)
    assert data.slice_doc_range(off, 1, 25) == (2, 4)
    assert data.slice_doc_range(off, 2, 25) == (4, 5)
