"""Prepare Qwen pools on CPU. Usage: .venv/bin/python scripts/prepare_qwen.py --root EXPERIMENT_ROOT
Replays the pinned public streams and validates full source hashes before accepting
the original held-out membership. Prefix and training pools start after the last
held-out row. Results live under families/qwen2.5-1.5b/data, separate from Apertus.
"""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from collapse import acl_snapshot as snap, config as C, data

MODEL = C.PHASES[C.QWEN_PHASE].model
MANIFEST = REPO / "runs/analysis/phase1/heldout"


def retokenize(stream, original, tok, common=None):
    """Consume exactly through the last registered source row; leave the iterator there."""
    indices = original["stream_index"]
    hashes = original["text_sha1"]
    tail = original["tail"]
    if (
        len(indices) == 0
        or len(indices) != len(hashes)
        or len(tail) != len(indices)
        or not np.all(np.diff(indices) > 0)
    ):
        raise ValueError("invalid held-out manifest")
    docs, sizes, truncated = [], [], []
    for i, text in enumerate(stream):
        j = len(docs)
        if i != indices[j]:
            continue
        if hashlib.sha1(text.encode()).hexdigest() != hashes[j]:
            raise ValueError(f"held-out source hash mismatch at row {i}")
        if common is not None and tail[j]:
            # Fixed source prefix, independent of either native truncated decode.
            other, shared_docs, byte_counts, prefix_hashes = common
            prefix = text[:128]
            while prefix:
                qids, aids = (t([prefix], add_special_tokens=False)["input_ids"][0] for t in (tok, other))
                if (0 < len(qids) < C.HELDOUT_MAX_TOKENS and 0 < len(aids) < C.HELDOUT_MAX_TOKENS
                        and not set(qids).intersection(tok.all_special_ids)
                        and not set(aids).intersection(other.all_special_ids)):
                    break
                prefix = prefix[:-1]
            if not prefix:
                raise ValueError(f"empty common content window at row {i}")
            shared_docs.append(np.array([data.document_start_id(tok), *qids], dtype=np.uint32))
            byte_counts.append(len(prefix.encode()))
            prefix_hashes.append(hashlib.sha256(prefix.encode()).hexdigest())
        ids = tok([text], add_special_tokens=False)["input_ids"][0]
        doc = [data.document_start_id(tok), *ids[: C.HELDOUT_MAX_TOKENS - 1]]
        truncated.append(len(ids) + 2 > C.HELDOUT_MAX_TOKENS)
        if not truncated[-1]:
            doc.append(tok.eos_token_id)
        docs.append(np.array(doc, dtype=np.uint32))
        sizes.append(len(tok.decode(doc[1:], skip_special_tokens=True).encode("utf-8")))
        if len(docs) == len(indices):
            break
    if len(docs) != len(indices) or not all(sizes):
        raise ValueError("incomplete held-out reconstruction or empty scored text")
    units = {
        "n_bytes": np.array(sizes),
        "truncated": np.array(truncated),
        "tail": tail,
        "text_sha1": hashes,
        "stream_index": indices,
        "n_targets": np.array([len(x) - 1 for x in docs]),
    }
    return docs, units


def source_rows(root, lang, src, revision):
    spool = root / "source-replay" / f"{lang}.jsonl.gz"
    if spool.is_file():
        rec = json.loads((spool.parent / f"{lang}.json").read_text())
        if rec != {"dataset": src.dataset, "config": src.config, "revision": revision,
                   "shuffle_seed": 1234, "shuffle_buffer": 10000, "sha256": snap.sha(spool)}:
            raise ValueError(f"{lang}: source spool receipt mismatch")
        with gzip.open(spool, "rt", encoding="utf8") as f:
            yield from map(json.loads, f)
        return
    from datasets import load_dataset
    rows = load_dataset(src.dataset, name=src.config, revision=revision, split="train",
                        streaming=True, token=False, columns=[src.text_field], batch_size=256)
    for row in rows.shuffle(seed=1234, buffer_size=10000):
        yield row[src.text_field]


def main():
    from datasets import load_dataset
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="verify all held-out hashes and save per-variety window summaries only",
    )
    parser.add_argument(
        "--tokenizer-dir", type=Path, help="local copy of the pinned tokenizer"
    )
    args = parser.parse_args()
    if args.tokenizer_dir:
        # The local path must contain the actual pinned vocabulary and special-token mapping.
        for filename, digest in {
            "config.json": "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77",
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
        }.items():
            if hashlib.sha256((args.tokenizer_dir / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f"{filename}: file differs from pinned tokenizer revision")
    root = args.root / "families" / MODEL
    tok = AutoTokenizer.from_pretrained(
        args.tokenizer_dir or C.MODEL_REGISTRY[MODEL], revision=C.QWEN_REVISION, token=False
    )
    summaries = {}
    aperture = None
    for lang, src in C.SOURCES.items():
        out = root / "data" / lang
        meta = json.loads((MANIFEST / f"{lang}.meta.json").read_text())
        rev = meta["revision_resolved"]["sha"]
        if not rev:
            raise ValueError(f"{lang}: missing pinned dataset revision")
        marker = out / "family.json"
        files = [out / path.name for path in snap.inputs(C.QWEN_PHASE)
                 if path.parent == snap.FAMILY / "data" / lang and path.name != marker.name]
        if marker.exists() and not args.audit_only:
            signature = json.loads(marker.read_text())
            if (
                signature.get("revision") != C.QWEN_REVISION
                or signature["model_id"] != C.MODEL_REGISTRY[MODEL]
                or signature["source_revision"] != rev
            ):
                raise ValueError(f"{lang}: prepared pool provenance mismatch")
            if signature.get("prepared_sha256") != {path.name: snap.sha(path) for path in files}:
                raise ValueError(f"{lang}: prepared pool hashes differ; use a fresh staging root")
            continue
        stream = source_rows(args.root, lang, src, rev)
        if aperture is None and not args.audit_only:
            aperture = AutoTokenizer.from_pretrained(meta["tokenizer"], revision=meta["tokenizer_snapshot"],
                                                     local_files_only=True, token=False)
        shared_docs, byte_counts, prefix_hashes = [], [], []
        common = None if args.audit_only else (aperture, shared_docs, byte_counts, prefix_hashes)
        reference = MANIFEST / f"{lang}.npz"
        if hashlib.sha256(reference.read_bytes()).hexdigest() != meta["npz_sha256"]:
            raise ValueError(f"{lang}: original held-out archive digest changed")
        with np.load(reference) as original:
            docs, units = retokenize(stream, original, tok, common)

        summary = {
            "revision": C.QWEN_REVISION,
            "model_id": C.MODEL_REGISTRY[MODEL],
            "source_revision": rev,
            "eos_id": tok.eos_token_id,
            "start_id": data.document_start_id(tok),
            "truncated_fraction": float(units["truncated"].mean()),
            "tail_truncated_fraction": float(units["truncated"][units["tail"]].mean()),
            "bytes_per_target": float(units["n_bytes"].sum() / units["n_targets"].sum()),
        }
        summary["documents"] = len(docs)
        summary["tail_documents"] = int(units["tail"].sum())
        print(lang, json.dumps(summary), flush=True)
        if args.audit_only:
            summaries[lang] = summary
            continue
        needed_tokens = (C.PHASES[C.QWEN_PHASE].generations + 1) * C.real_slice_tokens(lang)
        prepared = data.prepare_language(
            lang,
            root,
            tok,
            stream=stream,
            fixed_heldout=(docs, units["tail"]),
            pool_tokens=needed_tokens,
        )
        if prepared["train_tokens"] < needed_tokens or prepared["prefix_docs"] != C.PREFIX_DOCS:
            raise ValueError(f"{lang}: insufficient training or sampling data for the full trajectory")
        data.write_docs(out / "shared_tail", shared_docs)
        units.update(shared_tail_bytes=byte_counts, shared_tail_sha256=prefix_hashes)
        np.savez_compressed(out / "heldout_units.npz", **units)
        summary["prepared_sha256"] = {path.name: snap.sha(path) for path in files}
        partial = marker.with_suffix(".partial")
        partial.write_text(json.dumps(summary, indent=2))
        partial.replace(marker)
    if args.audit_only:
        args.root.mkdir(parents=True, exist_ok=True)
        (args.root / "qwen_heldout_audit.json").write_text(json.dumps(summaries, indent=2) + "\n")
        return
    if not (root / "data/belebele.json").exists():
        source = args.root / "data/belebele.json"
        if source.exists():
            from shutil import copyfile

            copyfile(source, root / "data/belebele.json")
        else:
            bb = json.loads((REPO / "runs/analysis/phase1/belebele.json").read_text())["reconstruction"]
            rows = {
                lang: load_dataset(
                    bb["dataset"], cfg, split="test", revision=bb["dataset_revision"], token=False
                )
                for lang, cfg in C.BELEBELE.items()
            }
            data.prepare_belebele(root, rows_by_lang=rows)


if __name__ == "__main__":
    main()
