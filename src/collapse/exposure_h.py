"""Addendum H: recency control (Devanagari Hindi), F's seed-1 replication, and an
optional Swahili condition, all on F's recipe and code path (``exposure.run_stage`` -> ``chain.run_cell``).

CPU prep replays the five pools (D snapshot hashes), rebuilds F's fresh English and hi-Latn pools (which must equal
F's byte for byte) and builds fresh hi and sw pools of exactly F's N tokens. GPU stages reuse
``exposure.run_stage``.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import config as C
from . import exposure as X

N_F = 39_621_079  # F's realized N
F_FRESH_SHA256 = {  # F's fresh-pool receipt (results/audit/acl/exposure/receipts/prep_receipt.json)
    "hi_latn.bin": "fcba8545ac2b25fd7a21e25099a178a03a127826a127f4c3d9385a1eb51a8e19",
    "hi_latn_offsets.npy": "8ca1581832bf0e838222c3a9cbdd02735938b67a75f7996688c6d47b1d41549e",
    "en.bin": "1cf55bdd244a9e22465afb79ad8b51b9e8461c25dac80787f9437f19c1d91794",
    "en_offsets.npy": "05508f6056d853690cc35ab3c888df44ff1ab4458ff5a29bd8b3c37b5ec5f4c5",
}
CONDITIONS = {"phi": "acl-exposure-phi-v1", "p": "acl-exposure-p-v1", "c": "acl-exposure-c-v1",
              "psw": "acl-exposure-psw-v1"}
FRESH_LANGS = ("en", "hi", "sw")  # read right after their own replay (the stream must not idle)


def prepare(root: Path, manifest: dict, heldout_sha1: dict, log=print, stream_fn=X.source_stream,
            tokenizer=None, n: int = N_F, f_fresh: dict = F_FRESH_SHA256) -> dict:
    """F's prep, plus fresh hi and sw pools of exactly ``n`` tokens; en and hi-Latn must equal F's pools."""
    from .data import prepare_belebele, prepare_language

    receipt = {"addendum": "H", "base": {}, "pools": {}, "records": {}, "fresh": {}, "status": "running", "N": n}
    heldout_sha1 = {lang: set(v) for lang, v in heldout_sha1.items()}
    if tokenizer is None:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        names = [Path(k).name for k in manifest["base"]]
        snapshot_download(C.MODELS["apertus-0.5b"], revision=X.BASE_REVISION, local_dir=root / X.BASE_DIR,
                          allow_patterns=names)
        for rel, expected in manifest["base"].items():
            got = X.sha256(root / rel)
            receipt["base"][rel] = got
            if got != expected:
                raise ValueError(f"base file differs from the D snapshot: {rel}")
        tokenizer = AutoTokenizer.from_pretrained(root / X.BASE_DIR, local_files_only=True)
    recorders, fresh = {}, {}
    for lang in C.LANGS:
        rev = manifest["source_manifests"][lang]["revision"]
        rec = X.Recorder(stream_fn(lang, rev))
        meta = prepare_language(lang, root, tokenizer, stream=rec, log=log)
        recorders[lang] = rec
        for name in X.POOL_FILES:
            rel = f"data/{lang}/{name}"
            got = X.sha256(root / rel)
            receipt["pools"][rel] = got
            if got != manifest["files"][rel]:
                receipt["status"] = "pool_mismatch"
                raise ValueError(f"replayed pool differs from the D snapshot: {rel}")
        for name in X.RECORD_FILES:
            receipt["records"][f"data/{lang}/{name}"] = X.sha256(root / "data" / lang / name)
        receipt["pools"][f"{lang}:consumed_rows"] = rec.rows
        receipt["pools"][f"{lang}:meta"] = meta
        log(f"[prep] {lang} replay verified; consumed {rec.rows:,} rows")
        if lang in FRESH_LANGS:
            fresh[lang] = X.fresh_docs(rec.it, tokenizer, rec, heldout_sha1[lang], n) + (rec.rows,)
            log(f"[prep] {lang} fresh: {fresh[lang][1]}")
    if not (root / "data" / "belebele.json").exists():
        prepare_belebele(root)
    bb = X.sha256(root / "data" / "belebele.json")
    receipt["records"]["data/belebele.json"] = bb
    receipt["records"]["belebele_matches_d_snapshot"] = bb == manifest["files"].get("data/belebele.json")

    # hi-Latn exactly as F: rest of the shuffled train stream, then the test split; must reproduce F's N.
    rec = recorders["hi_latn"]
    rev = manifest["source_manifests"]["hi_latn"]["revision"]

    def hil_rows():
        yield from rec.it
        yield from stream_fn("hi_latn", rev, split="test", shuffle=False)

    docs, stats = X.fresh_docs(hil_rows(), tokenizer, rec, heldout_sha1["hi_latn"], C.EXPOSURE_MAX_TOKENS)
    receipt["fresh"]["hi_latn"] = X.write_fresh(root, "hi_latn", docs, {"filter": stats, "consumed_rows": rec.rows,
                                                                         "sources": ["train-after-pool", "test"]})
    if stats["tokens"] != n:
        receipt["status"] = "hi_latn_n_differs"
        raise ValueError(f"replayed hi-Latn pool has {stats['tokens']:,} tokens, not F's {n:,}")
    for lang in FRESH_LANGS:
        docs, stats, consumed = fresh[lang]
        if stats["tokens"] < n:
            receipt["fresh"][lang] = {"status": "insufficient", "filter": stats, "consumed_rows": consumed}
            if lang == "sw":  # item 4 is dropped; items 1-3 are unaffected
                log(f"[prep] sw: only {stats['tokens']:,} fresh tokens; item 4 dropped")
                continue
            receipt["status"] = f"insufficient_{lang}"
            raise ValueError(f"only {stats['tokens']:,} fresh {lang} tokens (< {n:,})")
        receipt["fresh"][lang] = X.write_fresh(root, lang, docs, {"filter": stats, "consumed_rows": consumed,
                                                                   "sources": ["train-after-pool"]})
    got = {**receipt["fresh"]["hi_latn"]["sha256"], **receipt["fresh"]["en"]["sha256"]}
    receipt["f_pools_identical"] = got == f_fresh
    if not receipt["f_pools_identical"]:
        receipt["status"] = "f_pool_mismatch"
        raise ValueError(f"fresh en/hi-Latn pools differ from F's: {got}")
    receipt["status"] = "verified"
    (root / "data" / "fresh" / "prep_receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt
