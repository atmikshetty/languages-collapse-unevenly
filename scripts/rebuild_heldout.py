"""Rebuild the held-out documents on CPU and record their byte, character and word lengths.

The held-out set (``data/<lang>/heldout.bin``) is not released, but it is a deterministic
function of the source stream and the tokenizer, so it can be rebuilt locally. This script follows
``collapse.data.prepare_language`` exactly up to the point where the 1000 held-out documents are
collected, and stops there (no prefix pool, no training pool, no word-frequency table).

For every held-out document it saves per-document arrays in eval.json order (see
``runs/analysis/phase1/heldout_report.md`` for the format) and verifies the rebuilt target counts against
``doc_n`` in the 0.5B and 1.5B gen-0 ``eval.json``. A language is only written if all 1000 match.

Usage (one language at a time; streams the source, never downloads it):
    .venv/bin/python scripts/rebuild_heldout.py en [--revision <dataset commit sha>]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from collapse import config as C  # noqa: E402
from collapse import data  # noqa: E402
from collapse import textstats as ts  # noqa: E402

OUT = REPO / "runs" / "analysis" / "phase1" / "heldout"
EVAL_JSONS = {
    "apertus-0.5b": REPO / "runs/volume/runs/main-small/apertus-0.5b/gen0-default-s0/eval.json",
    "apertus-1.5b": REPO / "runs/volume/runs/large/apertus-1.5b/gen0-default-s0/eval.json",
}
# prepare_language tokenizes with the 0.5B tokenizer for both models.
TOKENIZER_MODEL = "apertus-0.5b"
SHUFFLE_SEED = 1234  # as in prepare_language
SHUFFLE_BUFFER = 10_000  # as in prepare_language


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(C.MODELS[TOKENIZER_MODEL], local_files_only=True)


def tokenizer_snapshot() -> str:
    from huggingface_hub import try_to_load_from_cache

    p = try_to_load_from_cache(C.MODELS[TOKENIZER_MODEL], "tokenizer.json")
    return Path(p).parent.name if isinstance(p, str) else "unknown"


def source_texts(lang: str, revision: str | None = None):
    """The same stream prepare_language builds (optionally pinned to a dataset commit)."""
    from datasets import load_dataset

    src = C.SOURCES[lang]
    kw = {"revision": revision} if revision else {}
    stream = load_dataset(src.dataset, name=src.config, split="train", streaming=True, **kw)
    stream = stream.shuffle(seed=SHUFFLE_SEED, buffer_size=SHUFFLE_BUFFER)
    return (row[src.text_field] for row in stream)


def resolved_revision(lang: str, revision: str | None) -> dict:
    """Commit sha and date the stream resolves to (queried at run time, so recorded, not guaranteed)."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(C.SOURCES[lang].dataset, revision=revision)
        return {"sha": info.sha, "last_modified": str(info.last_modified)}
    except Exception as e:  # network hiccup should not kill the rebuild; the doc_n check is what counts
        return {"sha": None, "error": repr(e)}


def collect(texts_iter, tokenizer, heldout_docs: int = C.HELDOUT_DOCS, extra: int = 2):
    """Run prepare_language's batch/filter loop until ``heldout_docs`` held-out docs are collected.

    Returns (held, consumed): ``held`` is a list of dicts (stored doc, source text, source token ids,
    stream index); ``consumed`` is every source text read, in order, for the cross-check. Reading
    continues until ``extra`` more documents survive the filter, so prepare_language itself can be
    replayed on ``consumed`` (it needs at least one prefix and one training document after the held-out).
    """
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    held, consumed = [], []
    survivors_after = 0
    skipped = 0
    while len(held) < heldout_docs or survivors_after < extra:
        batch = []
        for t in texts_iter:
            batch.append(t)
            if len(batch) == data.BATCH:
                break
        if not batch:
            break
        ids = tokenizer(batch, add_special_tokens=False)["input_ids"]
        for text, tok in zip(batch, ids):
            idx = len(consumed)
            consumed.append(text)
            if len(tok) < data.MIN_DOC_TOKENS:
                if len(held) < heldout_docs:
                    skipped += 1
                continue
            if len(held) < heldout_docs:
                doc = np.array([bos] + tok[: data.MAX_DOC_TOKENS - 2] + [eos], dtype=np.uint32)
                held.append({"doc": doc[: C.HELDOUT_MAX_TOKENS], "text": text, "tok": tok, "stream_index": idx})
            else:
                survivors_after += 1
    return held, consumed, skipped


def crosscheck_prepare_language(lang: str, consumed: list[str], tokenizer, held: list[dict]) -> dict:
    """Replay collapse.data.prepare_language on the consumed texts and compare held-out docs."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        data.prepare_language(lang, root, tokenizer, pool_tokens=1, heldout_docs=len(held), prefix_docs=1,
                              stream=consumed, log=lambda *_: None)
        flat, off = data.read_docs(root / "data" / lang / "heldout")
        ref = [np.array(flat[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
    same = len(ref) == len(held) and all(np.array_equal(r, h["doc"]) for r, h in zip(ref, held))
    return {"prepare_language_docs": len(ref), "identical_token_ids": bool(same)}


def doc_stats(held: list[dict], tokenizer) -> dict[str, np.ndarray]:
    eos = tokenizer.eos_token_id
    specials = set(tokenizer.all_special_ids)
    cols: dict[str, list] = {k: [] for k in (
        "n_targets", "n_bytes", "n_chars", "n_words", "ends_with_eos", "full_len", "hit_max_doc_cap",
        "stored_len", "stream_index", "n_bytes_source", "decode_matches_source", "n_replacement_chars",
        "n_inner_special_tokens", "text_sha1")}
    max_text = C.HELDOUT_MAX_TOKENS - 1  # text tokens that fit after BOS in a stored doc
    for h in held:
        doc, text, tok = h["doc"], h["text"], h["tok"]
        scored = tokenizer.decode(doc[1:], skip_special_tokens=True)  # as prepare_language's held_texts
        full_len = len(tok)
        n_text = min(full_len, data.MAX_DOC_TOKENS - 2, max_text)
        ends = full_len + 2 <= C.HELDOUT_MAX_TOKENS  # the appended EOS survived the 1024 cut
        assert len(doc) == 1 + n_text + int(ends), (len(doc), full_len)
        assert not ends or int(doc[-1]) == eos
        # Bytes of the source text covered by the stored text tokens, from the tokenizer's char offsets.
        enc = tokenizer([text], add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"][0] == tok
        end_char = enc["offset_mapping"][0][n_text - 1][1]
        cols["n_targets"].append(len(doc) - 1)
        cols["n_bytes"].append(len(scored.encode("utf-8")))
        cols["n_chars"].append(len(scored))
        cols["n_words"].append(len(ts.words(scored)))
        cols["ends_with_eos"].append(ends)
        cols["full_len"].append(full_len)
        cols["hit_max_doc_cap"].append(full_len > data.MAX_DOC_TOKENS - 2)
        cols["stored_len"].append(len(doc))
        cols["stream_index"].append(h["stream_index"])
        cols["n_bytes_source"].append(len(text[:end_char].encode("utf-8")))
        cols["decode_matches_source"].append(scored == text[:end_char])
        cols["n_replacement_chars"].append(scored.count("�") - text[:end_char].count("�"))
        cols["n_inner_special_tokens"].append(sum(int(t) in specials for t in doc[1:n_text + 1]))
        cols["text_sha1"].append(hashlib.sha1(text.encode("utf-8")).hexdigest())
    dtypes = {"ends_with_eos": bool, "hit_max_doc_cap": bool, "decode_matches_source": bool, "text_sha1": "U40"}
    return {k: np.array(v, dtype=dtypes.get(k, np.int64)) for k, v in cols.items()}


def verify(lang: str, n_targets: np.ndarray) -> dict:
    out = {}
    for model, path in EVAL_JSONS.items():
        doc_n = np.asarray(json.loads(path.read_text())[lang]["doc_n"], dtype=np.int64)
        same_len = len(doc_n) == len(n_targets)
        eq = same_len and bool(np.array_equal(doc_n, n_targets))
        first_bad = None
        if same_len and not eq:
            first_bad = int(np.flatnonzero(doc_n != n_targets)[0])
        out[model] = {
            "eval_json": str(path.relative_to(REPO)), "n_docs": int(len(doc_n)), "exact_match": eq,
            "n_mismatch": int((doc_n != n_targets).sum()) if same_len else None, "first_mismatch": first_bad,
            "sum_doc_n": int(doc_n.sum()), "sum_rebuilt": int(n_targets.sum()),
        }
    return out


def tail_flags(lang: str) -> np.ndarray:
    ev = json.loads(EVAL_JSONS["apertus-0.5b"].read_text())[lang]
    tail = np.asarray(ev["tail"], dtype=bool)
    tail15 = np.asarray(json.loads(EVAL_JSONS["apertus-1.5b"].read_text())[lang]["tail"], dtype=bool)
    assert np.array_equal(tail, tail15), "tail flags differ between 0.5B and 1.5B eval.json"
    return tail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lang", choices=C.LANGS)
    ap.add_argument("--revision", default=None, help="dataset commit sha to pin (default: main)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    t0 = time.time()
    tok = load_tokenizer()
    rev = resolved_revision(a.lang, a.revision)
    print(f"[{a.lang}] source {C.SOURCES[a.lang]} revision={a.revision or 'main'} -> {rev}", flush=True)
    held, consumed, skipped = collect(source_texts(a.lang, a.revision), tok)
    print(f"[{a.lang}] read {len(consumed)} rows, {len(held)} held-out, {skipped} short docs skipped "
          f"({time.time() - t0:.0f}s)", flush=True)
    if len(held) < C.HELDOUT_DOCS:
        print(f"[{a.lang}] FAIL: source ran out at {len(held)} held-out docs")
        return 1
    stats = doc_stats(held, tok)
    check = verify(a.lang, stats["n_targets"])
    xcheck = crosscheck_prepare_language(a.lang, consumed, tok, held)
    ok = all(v["exact_match"] for v in check.values()) and xcheck["identical_token_ids"]
    print(f"[{a.lang}] verify {json.dumps(check)}\n[{a.lang}] prepare_language replay {xcheck}", flush=True)
    meta = {
        "lang": a.lang, "source": dataclasses.asdict(C.SOURCES[a.lang]),
        "revision_requested": a.revision, "revision_resolved": rev,
        "tokenizer": C.MODELS[TOKENIZER_MODEL], "tokenizer_snapshot": tokenizer_snapshot(),
        "shuffle": {"seed": SHUFFLE_SEED, "buffer_size": SHUFFLE_BUFFER},
        "rows_read": len(consumed), "last_heldout_stream_index": int(stats["stream_index"][-1]),
        "short_docs_skipped": skipped, "verify": check, "prepare_language_replay": xcheck, "verified": ok,
        "elapsed_s": round(time.time() - t0, 1),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    if not ok:
        (a.out / f"{a.lang}.failed.json").write_text(json.dumps(meta, indent=2))
        print(f"[{a.lang}] FAIL: not written; see {a.lang}.failed.json")
        return 1
    stats["tail"] = tail_flags(a.lang)
    docs = [h["doc"] for h in held]
    token_offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    token_offsets[1:] = np.cumsum([len(d) for d in docs])
    np.savez_compressed(a.out / f"{a.lang}.npz", **stats, token_ids=np.concatenate(docs).astype(np.uint32),
                        token_offsets=token_offsets)
    meta["npz_sha256"] = hashlib.sha256((a.out / f"{a.lang}.npz").read_bytes()).hexdigest()
    (a.out / f"{a.lang}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{a.lang}] OK: wrote {a.lang}.npz ({(a.out / f'{a.lang}.npz').stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # The datasets streaming iterator leaves non-daemon reader threads behind once we stop early,
    # which keeps the interpreter alive after main() returns; all outputs are written by now.
    os._exit(code)
