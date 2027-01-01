"""Addendum G: Addendum E's protocol at generation 1 with Qwen2.5-0.5B.

CPU prep downloads the pinned 0.5B base, checks it against the registered Hub blob IDs and weight
SHA-256, and replays E's pool preparation into ``families/qwen2.5-0.5b/data``. Every pool file must
equal E's frozen snapshot (the tokenizer files are byte-identical across the two sizes). GPU stages:
``g0`` (shared generation 0 for one seed), ``r1`` (real control from the base, no teacher) and ``a1``
(replacement from that seed's generation-0 samples).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import config as C

PHASE = C.QWEN05_PHASE
GPU_STAGES = ("g0", "r1", "a1")

FAMILY = Path("families") / C.PHASES[PHASE].model
E_FAMILY = Path("families") / C.PHASES[C.QWEN_PHASE].model
BASE_FILES = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "vocab.json", "merges.txt")
# Git blob IDs at the pinned revision (Hub tree). All but config.json equal E's pinned 1.5B blobs.
BLOBS = {"config.json": "141506237b9022c4ab3e01734cfafb9310b57d2d",
         "generation_config.json": "cbbb3133034e192527e5321b4c679154e4819ab8",
         "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
         "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
         "tokenizer_config.json": "ba7e4c5637b9732dadcd66286ce48334e8b31e9e",
         "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569"}
WEIGHTS_SHA = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
WEIGHTS_BYTES = 988_097_824
POOL_NAMES = ("train.bin", "train_offsets.npy", "heldout.bin", "heldout_offsets.npy", "heldout_tail.npy",
              "meta.json", "prefix.npy", "wordfreq.json", "heldout_units.npz", "family.json",
              "shared_tail.bin", "shared_tail_offsets.npy")
# np.savez_compressed stamps the write time into the zip, and family.json records that file's hash,
# so these two are checked by content (units against E's evaluated windows; summary against E's audit).
CONTENT_CHECKED = ("heldout_units.npz", "family.json")


def sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def e_pool_hashes(e_manifest: dict) -> dict:
    """E's frozen pool hashes mapped onto G's family path (byte-compared files only)."""
    out = {}
    for rel, digest in e_manifest["files"].items():
        p = Path(rel)
        if p.parts[:2] != E_FAMILY.parts or p.parts[2] != "data" or p.name in CONTENT_CHECKED:
            continue
        out[str(FAMILY.joinpath(*p.parts[2:]))] = digest
    expected = 1 + len(C.LANGS) * (len(POOL_NAMES) - len(CONTENT_CHECKED))
    if len(out) != expected:
        raise ValueError(f"expected {expected} byte-checked pool files from E, found {len(out)}")
    return out


# ---------------------------------------------------------------- CPU prep


def verify_base(base: Path) -> dict:
    names = sorted(p.name for p in base.iterdir() if p.is_file())
    if names != sorted(BASE_FILES):
        raise ValueError(f"unexpected base file set: {names}")
    for name, blob in BLOBS.items():
        if git_blob((base / name).read_bytes()) != blob:
            raise ValueError(f"{name}: differs from the pinned Hub blob")
    if (base / "model.safetensors").stat().st_size != WEIGHTS_BYTES or sha256(base / "model.safetensors") != WEIGHTS_SHA:
        raise ValueError("Qwen2.5-0.5B weight SHA-256 mismatch")
    return {str(FAMILY / "base" / n): sha256(base / n) for n in BASE_FILES}


def cpu_forward(base: Path) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16).eval()
    if model.config.eos_token_id != tok.eos_token_id or tok.eos_token_id != 151643:
        raise ValueError("unexpected model/tokenizer EOS")
    with torch.inference_mode():
        ids = tok("Hello दुनिया", return_tensors="pt").input_ids
        logits = model(ids).logits
    if not torch.isfinite(logits).all() or logits.size(-1) != model.config.vocab_size:
        raise ValueError("invalid CPU forward")
    return {"parameters": sum(p.numel() for p in model.parameters()), "dtype": str(model.dtype),
            "logits_shape": list(logits.shape), "finite_logits": True, "eos_token_id": tok.eos_token_id}


def prepare_pools(root: Path, inputs: dict, tok, aperture, pq, log=print) -> dict:
    """E's per-variety preparation (scripts/prepare_qwen.py main loop) into G's family directory.

    ``inputs[lang]`` holds the original held-out arrays and pinned source revision; ``pq`` is the
    prepare_qwen module (retokenize, source_rows); ``tok`` is the pinned Qwen tokenizer.
    """
    import numpy as np

    from . import data

    family = root / FAMILY
    out_meta = {}
    for lang, src in C.SOURCES.items():
        out = family / "data" / lang
        item = inputs[lang]
        stream = pq.source_rows(root, lang, src, item["revision"])
        shared_docs, byte_counts, prefix_hashes = [], [], []
        docs, units = pq.retokenize(stream, item["original"], tok, (aperture, shared_docs, byte_counts,
                                                                     prefix_hashes))
        summary = {
            "revision": C.QWEN_REVISION,
            "model_id": C.MODEL_REGISTRY["qwen2.5-1.5b"],  # E's pinned tokenizer identity (byte-identical files)
            "source_revision": item["revision"],
            "eos_id": tok.eos_token_id,
            "start_id": data.document_start_id(tok),
            "truncated_fraction": float(units["truncated"].mean()),
            "tail_truncated_fraction": float(units["truncated"][units["tail"]].mean()),
            "bytes_per_target": float(units["n_bytes"].sum() / units["n_targets"].sum()),
        }
        summary["documents"] = len(docs)
        summary["tail_documents"] = int(units["tail"].sum())
        needed = (C.PHASES[C.QWEN_PHASE].generations + 1) * C.real_slice_tokens(lang)  # E's pool size
        prepared = data.prepare_language(lang, family, tok, stream=stream, fixed_heldout=(docs, units["tail"]),
                                         pool_tokens=needed, log=log)
        if prepared["train_tokens"] < needed or prepared["prefix_docs"] != C.PREFIX_DOCS:
            raise ValueError(f"{lang}: insufficient training or sampling data")
        data.write_docs(out / "shared_tail", shared_docs)
        units.update(shared_tail_bytes=byte_counts, shared_tail_sha256=prefix_hashes)
        np.savez_compressed(out / "heldout_units.npz", **units)
        summary["prepared_sha256"] = {n: sha256(out / n) for n in POOL_NAMES if n != "family.json"}
        (out / "family.json").write_text(json.dumps(summary, indent=2))
        out_meta[lang] = prepared
        log(f"[prep] {lang} prepared {prepared}")
    return out_meta


def check_pools(root: Path, e_manifest: dict, e_units: dict, e_audit: dict) -> dict:
    """Byte-compare 51 files with E's snapshot; content-compare units and summaries."""
    import numpy as np

    report = {"byte_equal": {}, "units_equal": {}, "summary_equal": {}}
    for rel, expected in e_pool_hashes(e_manifest).items():
        got = sha256(root / rel)
        report["byte_equal"][rel] = got == expected
        if got != expected:
            raise ValueError(f"replayed pool differs from E's snapshot: {rel}")
    for lang in C.LANGS:
        d = root / FAMILY / "data" / lang
        with np.load(d / "heldout_units.npz") as z:
            units = {k: z[k].tolist() for k in z.files}
        if units != e_units[lang]:
            raise ValueError(f"{lang}: held-out windows differ from E's evaluated units")
        report["units_equal"][lang] = True
        summary = json.loads((d / "family.json").read_text())
        prepared = summary.pop("prepared_sha256")
        if summary != e_audit[lang]:
            raise ValueError(f"{lang}: preparation summary differs from E's audit")
        if prepared != {n: sha256(d / n) for n in POOL_NAMES if n != "family.json"}:
            raise ValueError(f"{lang}: family.json does not bind the written files")
        report["summary_equal"][lang] = True
    return report


def snapshot_files(root: Path) -> dict:
    """Every input a GPU stage reads: the 7 base files and all 61 pool files."""
    files = {str(FAMILY / "base" / n): sha256(root / FAMILY / "base" / n) for n in BASE_FILES}
    files[str(FAMILY / "data/belebele.json")] = sha256(root / FAMILY / "data/belebele.json")
    for lang in C.LANGS:
        for n in POOL_NAMES:
            rel = FAMILY / "data" / lang / n
            files[str(rel)] = sha256(root / rel)
    return files


def prepare(root: Path, payload: dict, pq, log=print) -> dict:
    """Full CPU data preparation; returns a receipt with status 'verified' only if every check passed."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from . import data

    receipt = {"status": "running", "phase": PHASE, "revision": C.QWEN05_REVISION}
    base = root / FAMILY / "base"
    snapshot_download(C.MODEL_REGISTRY["qwen2.5-0.5b"], revision=C.QWEN05_REVISION, local_dir=base,
                      allow_patterns=list(BASE_FILES))
    receipt["base"] = verify_base(base)
    receipt["cpu_forward"] = cpu_forward(base)
    log(f"[prep] base verified {receipt['cpu_forward']}")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    ap = payload["aperture"]
    snapshot_download(ap["repo"], revision=ap["revision"],
                      allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"])
    aperture = AutoTokenizer.from_pretrained(ap["repo"], revision=ap["revision"], local_files_only=True, token=False)
    inputs = {}
    for lang in C.LANGS:
        import io

        import numpy as np

        z = np.load(io.BytesIO(payload["heldout"][lang]["npz"]))
        inputs[lang] = {"revision": payload["heldout"][lang]["revision"], "original": z}
    receipt["pools"] = prepare_pools(root, inputs, tok, aperture, pq, log=log)
    if not (root / FAMILY / "data/belebele.json").exists():
        from datasets import load_dataset

        bb = payload["belebele"]
        rows = {lang: load_dataset(bb["dataset"], cfg, split="test", revision=bb["dataset_revision"], token=False)
                for lang, cfg in C.BELEBELE.items()}
        data.prepare_belebele(root / FAMILY, rows_by_lang=rows)
    receipt["checks"] = check_pools(root, payload["e_manifest"], payload["e_units"], payload["e_audit"])
    receipt["files"] = snapshot_files(root)
    receipt["status"] = "verified"
    (root / FAMILY / "prep_receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


# ---------------------------------------------------------------- GPU stages


def verify_inputs(root: Path, snapshot: dict) -> None:
    if snapshot.get("phase") != PHASE or snapshot.get("status") != "verified":
        raise ValueError("not a verified Addendum G snapshot")
    if snapshot["base"][str(FAMILY / "base/model.safetensors")] != WEIGHTS_SHA:
        raise ValueError("unexpected base weights in snapshot")
    for rel, expected in snapshot["files"].items():
        if sha256(root / rel) != expected:
            raise ValueError(f"staged input changed: {rel}")


def run_stage(root: Path, stage: str, seed: int, device: str = "cuda", commit=lambda: None, log=print,
              **kw) -> dict:
    """``g0``: shared generation 0 (A lineage, samples all varieties). ``r1``: R1 from the base.
    ``a1``: A1 from the base on that seed's generation-0 samples."""
    from .chain import gen_dir, run_cell

    phase = C.PHASES[PHASE]
    if seed not in phase.seeds:
        raise ValueError("unregistered seed")
    if stage == "g0":
        records = run_cell(root, PHASE, "A", seed, device=device, commit=commit, log=log, max_gen=0, **kw)
        d = gen_dir(root, phase, C.ARMS["A"], seed, 0)
        finish = json.loads((d / "vllm_finish.json").read_text())
        if not (finish["stop"] > 0 and finish["length"] > 0):
            raise ValueError("generation 0 must observe both EOS and full-cap finishes")
        return {"records": records, "vllm_finish": finish}
    if stage == "r1":
        return {"records": run_cell(root, PHASE, "R", seed, device=device, commit=commit, log=log, max_gen=1, **kw)}
    if stage == "a1":
        if not (gen_dir(root, phase, C.ARMS["A"], seed, 0) / "done.json").exists():
            raise ValueError("generation 0 for this seed has not completed")
        records = run_cell(root, PHASE, "A", seed, device=device, commit=commit, log=log, max_gen=1, **kw)
        return {"records": [r for r in records if r["gen"] == 1]}
    raise ValueError(f"unknown stage {stage!r}")


# ---------------------------------------------------------------- remote bodies
