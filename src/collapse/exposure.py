"""Addendum F: pre-exposure before the native generation-1 protocol.

CPU prep replays the five original pools from pinned sources (verified against the D snapshot),
then collects fresh documents disjoint by hash from every consumed row. GPU stages: ``pre_g0``
(pre-expose the base on N fresh tokens, evaluate held-out, then native gen 0 from it) and
``a1r1`` (A1 and R1, both reset to the pre-exposed checkpoint).
"""

from __future__ import annotations

import hashlib
import json
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import config as C

CONDITIONS = {"p": "acl-exposure-p-v1", "c": "acl-exposure-c-v1"}
BASE_DIR = Path("families/apertus-0.5b/base")
BASE_REVISION = C.APERTUS_REPLAY_REVISION
POOL_FILES = ("train.bin", "train_offsets.npy", "heldout.bin", "heldout_offsets.npy", "heldout_tail.npy",
              "meta.json")
RECORD_FILES = ("prefix.npy", "wordfreq.json")
MIN_DOC_TOKENS = 64


def sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text_keys(text: str) -> tuple[str, str]:
    """SHA-1 of the raw text and of its normalized form (NFC, lowercase, collapsed whitespace)."""
    norm = " ".join(unicodedata.normalize("NFC", text).lower().split())
    return hashlib.sha1(text.encode()).hexdigest(), hashlib.sha1(norm.encode()).hexdigest()


class Recorder:
    """Wrap a text stream; every row pulled through it is 'consumed' (prep reads whole batches)."""

    def __init__(self, texts):
        self.it = iter(texts)
        self.raw: set[str] = set()
        self.norm: set[str] = set()
        self.rows = 0

    def __iter__(self):
        return self

    def __next__(self):
        text = next(self.it)
        raw, norm = text_keys(text)
        self.raw.add(raw)
        self.norm.add(norm)
        self.rows += 1
        return text


def fresh_docs(texts, tokenizer, consumed: Recorder, heldout_sha1: set[str], limit: int,
               batch: int = 512) -> tuple[list[np.ndarray], dict]:
    """Fresh documents in stream order, disjoint by raw/normalized hash; total tokens <= limit.

    The last document is truncated so the total equals ``limit`` exactly when the stream has more.
    """
    from .data import document_start_id

    bos, eos = document_start_id(tokenizer), tokenizer.eos_token_id
    seen_raw, seen_norm = set(consumed.raw), set(consumed.norm)
    docs, total = [], 0
    stats = {"rows": 0, "short": 0, "dup_consumed": 0, "dup_fresh": 0, "heldout_sha1": 0, "kept": 0,
             "truncated_last": False}
    it = iter(texts)
    while total < limit:
        chunk = [t for _, t in zip(range(batch), it)]
        if not chunk:
            break
        ids = tokenizer(chunk, add_special_tokens=False)["input_ids"]
        for text, tok in zip(chunk, ids):
            stats["rows"] += 1
            raw, norm = text_keys(text)
            if raw in heldout_sha1:
                stats["heldout_sha1"] += 1
                continue
            if raw in consumed.raw or norm in consumed.norm:
                stats["dup_consumed"] += 1
                continue
            if raw in seen_raw or norm in seen_norm:
                stats["dup_fresh"] += 1
                continue
            seen_raw.add(raw)
            seen_norm.add(norm)
            if len(tok) < MIN_DOC_TOKENS:
                stats["short"] += 1
                continue
            doc = np.array([bos] + tok + [eos], dtype=np.uint32)
            if total + len(doc) > limit:
                doc = doc[: limit - total]
                stats["truncated_last"] = True
            docs.append(doc)
            total += len(doc)
            stats["kept"] += 1
            if total >= limit:
                break
    stats["tokens"] = int(total)
    return docs, stats


def trim(docs: list[np.ndarray], n: int) -> tuple[list[np.ndarray], int]:
    """Stream-order prefix with exactly n tokens (last document truncated), or all if fewer."""
    out, total = [], 0
    for d in docs:
        if total >= n:
            break
        d = d[: n - total]
        out.append(d)
        total += len(d)
    return out, total


def write_fresh(root: Path, lang: str, docs: list[np.ndarray], receipt: dict) -> dict:
    from .data import write_docs

    out = root / "data" / "fresh"
    out.mkdir(parents=True, exist_ok=True)
    write_docs(out / lang, docs)
    receipt = {**receipt, "lang": lang, "docs": len(docs), "tokens": int(sum(len(d) for d in docs)),
               "sha256": {name: sha256(out / name) for name in (f"{lang}.bin", f"{lang}_offsets.npy")}}
    (out / f"{lang}.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def source_stream(lang: str, revision: str, split: str = "train", shuffle: bool = True):
    """The replay's exact streaming call (scripts/replay_r30.py)."""
    from datasets import load_dataset

    src = C.SOURCES[lang]
    stream = load_dataset(src.dataset, name=src.config, revision=revision, split=split, streaming=True,
                          token=False, columns=[src.text_field], batch_size=256)
    if shuffle:
        stream = stream.shuffle(seed=1234, buffer_size=10000)
    return (row[src.text_field] for row in stream)


def prepare(root: Path, manifest: dict, heldout_sha1: dict, log=print, stream_fn=source_stream,
            tokenizer=None) -> dict:
    """CPU prep: base download + hash check, pool replay + hash check, fresh hi-Latn then English."""
    from .data import prepare_belebele, prepare_language

    receipt = {"base": {}, "pools": {}, "records": {}, "fresh": {}, "status": "running"}
    heldout_sha1 = {lang: set(v) for lang, v in heldout_sha1.items()}
    if tokenizer is None:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        names = [Path(k).name for k in manifest["base"]]
        snapshot_download(C.MODELS["apertus-0.5b"], revision=BASE_REVISION, local_dir=root / BASE_DIR,
                          allow_patterns=names)
        for rel, expected in manifest["base"].items():
            got = sha256(root / rel)
            receipt["base"][rel] = got
            if got != expected:
                raise ValueError(f"base file differs from the D snapshot: {rel}")
        tokenizer = AutoTokenizer.from_pretrained(root / BASE_DIR, local_files_only=True)
    recorders = {}
    for lang in C.LANGS:
        rev = manifest["source_manifests"][lang]["revision"]
        rec = Recorder(stream_fn(lang, rev))
        meta = prepare_language(lang, root, tokenizer, stream=rec, log=log)
        recorders[lang] = rec
        for name in POOL_FILES:
            rel = f"data/{lang}/{name}"
            got = sha256(root / rel)
            receipt["pools"][rel] = got
            if got != manifest["files"][rel]:
                receipt["status"] = "pool_mismatch"
                raise ValueError(f"replayed pool differs from the D snapshot: {rel}")
        for name in RECORD_FILES:
            receipt["records"][f"data/{lang}/{name}"] = sha256(root / "data" / lang / name)
        receipt["pools"][f"{lang}:consumed_rows"] = rec.rows
        receipt["pools"][f"{lang}:meta"] = meta
        log(f"[prep] {lang} replay verified; consumed {rec.rows:,} rows")
        if lang == "en":  # read now (the stream must not idle); trimmed to N once N is known
            en_docs, en_stats = fresh_docs(rec.it, tokenizer, rec, heldout_sha1["en"], C.EXPOSURE_MAX_TOKENS)
            log(f"[prep] en fresh candidates: {en_stats}")
    if not (root / "data" / "belebele.json").exists():
        prepare_belebele(root)
    bb = sha256(root / "data" / "belebele.json")
    receipt["records"]["data/belebele.json"] = bb
    receipt["records"]["belebele_matches_d_snapshot"] = bb == manifest["files"].get("data/belebele.json")

    # hi-Latn: rest of the shuffled train stream, then the test split; N = min(all, 60M).
    rec = recorders["hi_latn"]
    rev = manifest["source_manifests"]["hi_latn"]["revision"]

    def hil_rows():
        yield from rec.it  # continue after the last consumed row, without recording it as consumed
        yield from stream_fn("hi_latn", rev, split="test", shuffle=False)

    docs, stats = fresh_docs(hil_rows(), tokenizer, rec, heldout_sha1["hi_latn"], C.EXPOSURE_MAX_TOKENS)
    n = stats["tokens"]
    receipt["fresh"]["hi_latn"] = write_fresh(root, "hi_latn", docs, {"filter": stats, "consumed_rows": rec.rows,
                                                                       "sources": ["train-after-pool", "test"]})
    if n < C.EXPOSURE_MIN_TOKENS:
        receipt["status"] = "insufficient_hi_latn"
        raise ValueError(f"only {n:,} fresh hi-Latn tokens (< {C.EXPOSURE_MIN_TOKENS:,})")
    docs, total = trim(en_docs, n)
    if total != n:
        raise ValueError("English stream ended before N tokens")
    receipt["fresh"]["en"] = write_fresh(root, "en", docs, {"filter_before_trim": en_stats,
                                                             "consumed_rows": recorders["en"].rows,
                                                             "sources": ["train-after-pool"]})
    receipt["N"] = n
    receipt["status"] = "verified"
    (root / "data" / "fresh" / "prep_receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def pre_dir(root: Path, phase_name: str, seed: int) -> Path:
    phase = C.PHASES[phase_name]
    return root / "runs" / phase.run_name / phase.model / f"pre-{C.EXPOSURE_ALL_PHASES[phase_name]}-s{seed}"


def load_fresh(root: Path, lang: str) -> list:
    from .data import read_docs

    receipt = json.loads((root / "data" / "fresh" / f"{lang}.json").read_text())
    for name, expected in receipt["sha256"].items():
        if sha256(root / "data" / "fresh" / name) != expected:
            raise ValueError(f"fresh pool changed: {name}")
    flat, off = read_docs(root / "data" / "fresh" / lang)
    docs = [(np.asarray(flat[a:b]), 0) for a, b in zip(off[:-1], off[1:])]
    if sum(len(d) for d, _ in docs) != receipt["tokens"]:
        raise ValueError("fresh pool token count differs from its receipt")
    return docs


def pre_expose(root: Path, phase_name: str, seed: int, device: str = "cuda", load_model=None, load_tok=None,
               commit=lambda: None, log=print, base=None) -> dict:
    """Continue pretraining the base on the condition's fresh pool; evaluate held-out (no Belebele)."""
    import torch

    from .evaluate import heldout
    from .train import train

    d = pre_dir(root, phase_name, seed)
    if (d / "done.json").exists():
        return json.loads((d / "done.json").read_text())
    phase, lang = C.PHASES[phase_name], C.EXPOSURE_ALL_PHASES[phase_name]
    # F's two pools, plus the condition's own pool for Addendum H phases (identical set for F phases)
    n = {l: json.loads((root / "data" / "fresh" / f"{l}.json").read_text())["tokens"]
         for l in set(C.EXPOSURE_PHASES.values()) | {lang}}
    if len(set(n.values())) != 1:
        raise ValueError(f"fresh pools are not token-matched: {n}")
    base = str(root / BASE_DIR) if base is None else base
    if load_model is None:
        from transformers import AutoModelForCausalLM

        def load_model(path):
            return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa",
                                                        local_files_only=True)
    if load_tok is None:
        from transformers import AutoTokenizer

        def load_tok(path):
            return AutoTokenizer.from_pretrained(path, local_files_only=True)
    t0 = time.time()
    d.mkdir(parents=True, exist_ok=True)
    tok = load_tok(base)
    model = load_model(base)
    docs = load_fresh(root, lang)
    rec = {"phase": phase_name, "lang": lang, "seed": seed, "init": base, "tokens": n[lang],
           "train_cfg": asdict(phase.train), "order_seed": 100 * seed + 50}
    t1 = time.time()
    rec["train"] = train(model, docs, phase.train, seed=100 * seed + 50, device=device, log=log)
    rec["train_s"] = time.time() - t1
    del docs
    t2 = time.time()
    ev = {l: heldout(model, root, l, device) for l in C.LANGS}
    (d / "eval.json").write_text(json.dumps(ev))
    rec["eval_s"] = time.time() - t2
    rec["eval_summary"] = {l: {k: ev[l][k] for k in ("nll", "nll_tail", "nll_head")} for l in ev}
    model.to(torch.bfloat16).save_pretrained(d / "ckpt", safe_serialization=True)
    tok.save_pretrained(d / "ckpt")
    del model
    if device == "cuda":
        torch._dynamo.reset()
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    rec["total_s"] = time.time() - t0
    (d / "done.json").write_text(json.dumps(rec, indent=2))
    commit()
    log(f"[pre {lang} s{seed}] done in {rec['total_s']:.0f}s {json.dumps(rec['eval_summary'])}")
    return rec


def run_stage(root: Path, phase_name: str, stage: str, seed: int, device: str = "cuda", commit=lambda: None,
              log=print, **kw) -> dict:
    """``pre_g0``: pre-expose, then native gen 0 from it. ``a1r1``: A1 then R1 from the same checkpoint."""
    from .chain import run_cell

    if phase_name not in C.EXPOSURE_ALL_PHASES or seed not in C.PHASES[phase_name].seeds:
        raise ValueError("unregistered Addendum F cell")
    ckpt = pre_dir(root, phase_name, seed) / "ckpt"
    timings = {}
    t = time.time()
    if stage == "pre_g0":
        pre = pre_expose(root, phase_name, seed, device=device, commit=commit, log=log,
                         **{k: v for k, v in kw.items() if k in ("load_model", "load_tok", "base")})
        timings["pre_s"] = time.time() - t
        cell_kw = {k: v for k, v in kw.items() if k in ("load_model", "load_tok", "sampler")}
        records = run_cell(root, phase_name, "P2_A", seed, device=device, commit=commit, log=log, max_gen=0,
                           base_override=ckpt, **cell_kw)
        return {"pre": pre, "records": records, "timings": timings}
    if stage == "a1r1":
        if not (pre_dir(root, phase_name, seed) / "done.json").exists():
            raise ValueError("pre_g0 has not completed")
        cell_kw = {k: v for k, v in kw.items() if k in ("load_model", "load_tok", "sampler")}
        records = []
        for arm in ("P2_A", "P2_R"):
            records += [r for r in run_cell(root, phase_name, arm, seed, device=device, commit=commit, log=log,
                                            max_gen=1, base_override=ckpt, **cell_kw) if r["gen"] == 1]
        return {"records": records, "timings": timings}
    raise ValueError(f"unknown stage {stage!r}")
