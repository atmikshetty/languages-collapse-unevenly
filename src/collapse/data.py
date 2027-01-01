"""Real-data preparation (runs once, CPU only).

Layout under ``root/data/<lang>/``:
- ``train.bin`` / ``train_offsets.npy``: real training pool, uint32 tokens, one doc per
  [offsets[i], offsets[i+1]). Each doc is [BOS] + text tokens + [EOS], capped at MAX_DOC_TOKENS.
  Generation g uses the docs that fall in token range [g*S, (g+1)*S), S = real_slice_tokens(lang).
- ``prefix.npy``: (PREFIX_DOCS, 1 + prefix_tokens) int32 prompts ([BOS] + first tokens of a doc).
- ``heldout.bin`` / ``heldout_offsets.npy`` / ``heldout_tail.npy``: evaluation docs, never trained on.
- ``wordfreq.json``: word counts over the training pool (words seen at least twice).
Plus ``root/data/belebele.json`` with passages, questions and answers per language.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import config as C
from . import textstats as ts

MAX_DOC_TOKENS = 4096
MIN_DOC_TOKENS = 64
BATCH = 512


def write_docs(path: Path, docs: list[np.ndarray]) -> None:
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(d) for d in docs])
    flat = np.concatenate(docs).astype(np.uint32) if docs else np.zeros(0, np.uint32)
    flat.tofile(path.with_suffix(".bin"))
    np.save(path.parent / f"{path.name}_offsets.npy", offsets)


def read_docs(path: Path) -> tuple[np.memmap, np.ndarray]:
    flat = np.memmap(path.with_suffix(".bin"), dtype=np.uint32, mode="r")
    offsets = np.load(path.parent / f"{path.name}_offsets.npy")
    return flat, offsets


def slice_doc_range(offsets: np.ndarray, g: int, slice_tokens: int, *,
                    max_slices: int | None = None) -> tuple[int, int]:
    """Doc indices whose starts fall in [g*S, (g+1)*S).

    The optional envelope check is for new slice policies only. With it, refuse
    generations outside the declared design and pools shorter than the complete
    envelope. Omitting it preserves historical behavior, including partial slices.
    """
    if max_slices is not None:
        if slice_tokens <= 0 or not 0 <= g < max_slices:
            raise ValueError(f"expected positive slice size and 0 <= generation < {max_slices}")
        required, available = max_slices * slice_tokens, int(offsets[-1])
        if available < required:
            raise ValueError(f"need {required:,} pool tokens for {max_slices} slices; "
                             f"only {available:,} available (short {required - available:,})")
    starts = offsets[:-1]
    a = int(np.searchsorted(starts, g * slice_tokens, side="left"))
    b = int(np.searchsorted(starts, (g + 1) * slice_tokens, side="left"))
    return a, b


def document_start_id(tokenizer):
    """Use the end-of-text boundary when the tokenizer has no dedicated BOS (Qwen base)."""
    start = tokenizer.bos_token_id
    if start is None:
        start = tokenizer.eos_token_id
    if start is None:
        raise ValueError("tokenizer requires a document boundary token")
    return start


def prepare_language(lang: str, root: Path, tokenizer, pool_tokens: int | None = None,
                     heldout_docs: int = C.HELDOUT_DOCS, prefix_docs: int = C.PREFIX_DOCS,
                     prefix_len: int = 32, stream=None, log=print, fixed_heldout=None) -> dict:
    """Stream one language's source and write held-out, prefix and training pools."""
    pool_tokens = pool_tokens or C.real_pool_tokens(lang)
    out = root / "data" / lang
    out.mkdir(parents=True, exist_ok=True)
    if stream is None:
        from datasets import load_dataset

        src = C.SOURCES[lang]
        stream = load_dataset(src.dataset, name=src.config, split="train", streaming=True)
        stream = stream.shuffle(seed=1234, buffer_size=10_000)
        field = src.text_field
        texts_iter = (row[field] for row in stream)
    else:
        texts_iter = iter(stream)

    bos, eos = document_start_id(tokenizer), tokenizer.eos_token_id
    held_texts, held_docs, prefixes, train_docs = [], [], [], []
    if fixed_heldout is not None:
        held_docs, fixed_tail = fixed_heldout
        if len(held_docs) != len(fixed_tail) or len(held_docs) != heldout_docs:
            raise ValueError("fixed held-out documents and tail flags must cover the same rows")
    words: Counter = Counter()
    n_train_tokens = 0
    done = False
    while not done:
        batch = []
        for t in texts_iter:
            batch.append(t)
            if len(batch) == BATCH:
                break
        if not batch:
            break
        ids = tokenizer(batch, add_special_tokens=False)["input_ids"]
        for text, tok in zip(batch, ids):
            if len(tok) < MIN_DOC_TOKENS:
                continue
            doc = np.array([bos] + tok[: MAX_DOC_TOKENS - 2] + [eos], dtype=np.uint32)
            if len(held_docs) < heldout_docs:
                held_docs.append(doc[: C.HELDOUT_MAX_TOKENS])
                held_texts.append(tokenizer.decode(doc[1: C.HELDOUT_MAX_TOKENS], skip_special_tokens=True))
            elif len(prefixes) < prefix_docs:
                prefixes.append(doc[: 1 + prefix_len].astype(np.int32))
            else:
                train_docs.append(doc)
                words.update(ts.words(text))
                n_train_tokens += len(doc)
                if n_train_tokens >= pool_tokens:
                    done = True
                    break
        if len(train_docs) and len(train_docs) % (BATCH * 20) < BATCH:
            log(f"[{lang}] train tokens {n_train_tokens:,}/{pool_tokens:,}")

    if n_train_tokens < pool_tokens:
        log(f"[{lang}] WARNING source ran out at {n_train_tokens:,} tokens")

    freq_pm = ts.per_million(words)
    tail = np.array(ts.tail_flags(held_texts, freq_pm) if fixed_heldout is None else fixed_tail, dtype=bool)
    write_docs(out / "train", train_docs)
    write_docs(out / "heldout", held_docs)
    np.save(out / "heldout_tail.npy", tail)
    np.save(out / "prefix.npy", np.stack(prefixes))
    (out / "wordfreq.json").write_text(
        json.dumps({w: n for w, n in words.items() if n >= 2}, ensure_ascii=False)
    )
    meta = {
        "lang": lang, "train_docs": len(train_docs), "train_tokens": int(n_train_tokens),
        "heldout_docs": len(held_docs), "prefix_docs": len(prefixes),
        "tail_docs": int(tail.sum()), "word_types": len(words),
        "rare_vocab": len(ts.rare_vocab(words)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"[{lang}] done {meta}")
    return meta


def prepare_belebele(root: Path, rows_by_lang: dict | None = None) -> dict:
    """Store Belebele passages and questions per language."""
    out: dict = {}
    for lang, cfg in C.BELEBELE.items():
        if rows_by_lang is None:
            from datasets import load_dataset

            rows = list(load_dataset("facebook/belebele", cfg, split="test"))
        else:
            rows = rows_by_lang[lang]
        passages = {}
        qs = []
        for r in rows:
            passages.setdefault(str(r["link"]) + "#" + str(r.get("passage_id", r["link"])), r["flores_passage"])
            qs.append({
                "passage": r["flores_passage"], "question": r["question"],
                "answers": [r[f"mc_answer{i}"] for i in range(1, 5)],
                "correct": int(r["correct_answer_num"]) - 1,
            })
        out[lang] = {"passages": list(passages.values()), "questions": qs}
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "belebele.json").write_text(json.dumps(out, ensure_ascii=False))
    return {lang: (len(v["passages"]), len(v["questions"])) for lang, v in out.items()}


def load_wordfreq(root: Path, lang: str) -> Counter:
    return Counter(json.loads((root / "data" / lang / "wordfreq.json").read_text()))
