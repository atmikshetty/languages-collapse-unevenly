"""CPU reconstruction, one pinned source at a time. Output is a candidate, pending provenance review."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from collapse import config as C, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lang", choices=C.LANGS)
    args = parser.parse_args()
    lang = args.lang
    archive = REPO / "runs/analysis/phase1/heldout"
    metadata = json.loads((archive / f"{lang}.meta.json").read_text())
    reference = archive / f"{lang}.npz"
    if hashlib.sha256(reference.read_bytes()).hexdigest() != metadata["npz_sha256"]:
        raise ValueError("held-out archive digest changed")
    with np.load(reference) as z:
        expected = dict(zip(z["stream_index"], z["text_sha1"], strict=True))
    src = C.SOURCES[lang]
    stream = load_dataset(src.dataset, name=src.config, revision=metadata["revision_resolved"]["sha"],
                          split="train", streaming=True, token=False, columns=[src.text_field], batch_size=256)
    def texts(spool):
        for index, row in enumerate(stream.shuffle(seed=1234, buffer_size=10000)):
            if index % 10000 == 0:
                print(f"{lang}: read {index:,} shuffled source rows", flush=True)
            text = row[src.text_field]
            if index in expected and hashlib.sha1(text.encode()).hexdigest() != expected[index]:
                raise ValueError(f"source identity mismatch at {lang}:{index}")
            spool.write(json.dumps(text, ensure_ascii=False) + "\n")
            yield text

    tok = AutoTokenizer.from_pretrained(metadata["tokenizer"], revision=metadata["tokenizer_snapshot"],
                                        local_files_only=True, token=False)
    spool_dir = args.root / "source-replay"
    spool_dir.mkdir(parents=True, exist_ok=True)
    part = spool_dir / f"{lang}.jsonl.gz.partial"
    with gzip.open(part, "wt", compresslevel=1, encoding="utf8") as spool:
        summary = data.prepare_language(lang, args.root, tok, stream=texts(spool))
    if summary != json.loads((REPO / "runs/data_meta.json").read_text())[lang]:
        raise ValueError(f"{lang}: replay differs from original preparation summary")
    finished = spool_dir / f"{lang}.jsonl.gz"
    part.replace(finished)
    with finished.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (spool_dir / f"{lang}.json").write_text(json.dumps({
        "dataset": src.dataset, "config": src.config, "revision": metadata["revision_resolved"]["sha"],
        "shuffle_seed": 1234, "shuffle_buffer": 10000, "sha256": digest,
    }, indent=2))


if __name__ == "__main__":
    main()
