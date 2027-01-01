"""Validate local prepared inputs and freeze their hashes in a manifest (Addenda D and E)."""
import argparse
import hashlib
import json
from importlib.metadata import version
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from collapse import acl_snapshot as snap, config as C, data
from preflight_r30 import verify as verify_r30


def verify_benchmark(path):
    bb = json.loads(path.read_text())
    reference = json.loads((REPO / "runs/analysis/phase1/belebele.json").read_text())["reconstruction"]
    for lang in C.LANGS:
        passages, questions = bb[lang]["passages"], bb[lang]["questions"]
        recorded = reference["languages"][lang]
        encoded = json.dumps(passages, ensure_ascii=False, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != recorded["ordered_text_sha256"]:
            raise ValueError(f"{lang}: historical benchmark passage hash mismatch")
        if len(questions) != recorded["questions"] or any(
            not q["passage"] or not q["question"] or len(q["answers"]) != 4
            or not all(q["answers"]) or q["correct"] not in range(4) for q in questions
        ):
            raise ValueError(f"{lang}: malformed benchmark questions")


def verify_weights(base):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # Git blob IDs from the pinned public Hub tree (the weight file is LFS).
    blobs = {"config.json": "169d606d5cf502a5628a52381586679a6d0caaab",
             "generation_config.json": "cbbb3133034e192527e5321b4c679154e4819ab8",
             "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
             "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
             "tokenizer_config.json": "ba7e4c5637b9732dadcd66286ce48334e8b31e9e",
             "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569"}
    for name, digest in blobs.items():
        contents = (base / name).read_bytes()
        if hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest() != digest:
            raise ValueError(f"{name}: differs from pinned Hub blob")
    if snap.sha(base / "model.safetensors") != snap.WEIGHTS_SHA:
        raise ValueError("Qwen 1.5B weight SHA-256 mismatch")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16).eval()
    if model.device.type != "cpu":
        raise ValueError("snapshot validation requires CPU placement")
    if model.config.eos_token_id != tok.eos_token_id or tok.eos_token_id != 151643:
        raise ValueError("unexpected model/tokenizer EOS")
    with torch.inference_mode():
        ids = tok("Hello दुनिया", return_tensors="pt").input_ids
        logits = model(ids).logits
        if not torch.isfinite(logits).all() or logits.size(-1) != model.config.vocab_size:
            raise ValueError("invalid CPU forward")
    report = {"device": model.device.type, "dtype": str(model.dtype),
              "parameters": sum(p.numel() for p in model.parameters()),
              "logits_shape": list(logits.shape), "finite_logits": True,
              "eos_token_id": tok.eos_token_id, "weights_bytes": (base / "model.safetensors").stat().st_size}
    return tok, report


def verify_qwen(root):
    folder = root / snap.FAMILY
    tok, report = verify_weights(folder / "base")
    pools = {}
    audit = json.loads((REPO / "runs/analysis/acl/qwen_heldout_audit.json").read_text())
    for lang in C.LANGS:
        src = folder / "data" / lang
        signature = json.loads((src / "family.json").read_text())
        files = [src / path.name for path in snap.inputs(C.QWEN_PHASE)
                 if path.parent == snap.FAMILY / "data" / lang and path.name != "family.json"]
        if signature.pop("prepared_sha256") != {path.name: snap.sha(path) for path in files}:
            raise ValueError(f"{lang}: outputs differ from CPU preparation")
        if signature != audit[lang]:
            raise ValueError(f"{lang}: differs from prior held-out audit")
        meta = json.loads((src / "meta.json").read_text())
        for name in ("train", "heldout", "shared_tail"):
            flat, off = data.read_docs(src / name)
            if off[0] != 0 or off[-1] != len(flat) or not np.all(np.diff(off) > 0):
                raise ValueError(f"{lang}: invalid {name} offsets")
            if flat.max() >= len(tok) or not np.all(flat[off[:-1]] == tok.eos_token_id):
                raise ValueError(f"{lang}: invalid {name} token IDs or start boundaries")
            if name == "train":
                np.testing.assert_array_equal(flat[off[1:] - 1], tok.eos_token_id)
                if len(off) != meta["train_docs"] + 1 or len(flat) != meta["train_tokens"]:
                    raise ValueError(f"{lang}: training meta mismatch")
                size = C.real_slice_tokens(lang)
                for g in range(3):
                    a, b = data.slice_doc_range(off, g, size, max_slices=3)
                    if off[b] - off[a] < int(C.DEFAULT_SHARES[lang] * 30_000_000):
                        raise ValueError(f"{lang}: insufficient slice {g}")
            else:
                n = C.HELDOUT_DOCS if name == "heldout" else audit[lang]["tail_documents"]
                if len(off) != n + 1 or np.any(np.diff(off) > C.HELDOUT_MAX_TOKENS):
                    raise ValueError(f"{lang}: invalid {name} windows")
                if name == "heldout":
                    native_targets = np.diff(off) - 1
                    terminal_ids = flat[off[1:] - 1]
                    byte_counts = [len(tok.decode(flat[a+1:b], skip_special_tokens=True).encode())
                                   for a, b in zip(off[:-1], off[1:])]
                else:
                    shared_text = [tok.decode(flat[a+1:b], skip_special_tokens=False).encode()
                                   for a, b in zip(off[:-1], off[1:])]
        prefix = np.load(src / "prefix.npy", mmap_mode="r")
        if (prefix.shape != (C.PREFIX_DOCS, 33) or prefix.min() < 0 or prefix.max() >= len(tok)
                or not np.all(prefix[:, 0] == tok.eos_token_id)):
            raise ValueError(f"{lang}: invalid prefix pool")
        with np.load(src / "heldout_units.npz") as u, np.load(
            REPO / f"runs/analysis/phase1/heldout/{lang}.npz"
        ) as original:
            for key in ("stream_index", "tail", "text_sha1"):
                np.testing.assert_array_equal(u[key], original[key])
            pools[lang] = {
                "train_tokens": meta["train_tokens"], "prefix_shape": list(prefix.shape),
                "heldout_docs": len(native_targets), "jointly_complete_tail_docs": int(
                    (u["tail"] & original["ends_with_eos"] & ~u["truncated"]).sum()),
                "shared_tail_docs": len(shared_text),
            }
            np.testing.assert_array_equal(u["tail"], np.load(src / "heldout_tail.npy"))
            np.testing.assert_array_equal(u["n_targets"], native_targets)
            np.testing.assert_array_equal(u["n_bytes"], byte_counts)
            np.testing.assert_array_equal(terminal_ids[~u["truncated"]], tok.eos_token_id)
            np.testing.assert_array_equal(native_targets[u["truncated"]], C.HELDOUT_MAX_TOKENS - 1)
            np.testing.assert_array_equal(u["shared_tail_bytes"], [len(t) for t in shared_text])
            np.testing.assert_array_equal(u["shared_tail_sha256"], [hashlib.sha256(t).hexdigest() for t in shared_text])
            if (len(u["shared_tail_sha256"]) != u["tail"].sum()
                    or len(u["shared_tail_bytes"]) != u["tail"].sum()
                    or not np.all(u["shared_tail_bytes"] > 0)):
                raise ValueError(f"{lang}: invalid common content windows")
        if not data.load_wordfreq(folder, lang):
            raise ValueError(f"{lang}: empty word-frequency pool")
    verify_benchmark(folder / "data/belebele.json")
    return report, pools


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("D", "E"))
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--original-slices", type=Path, help="independently sourced historical D digests only")
    ap.add_argument("--replay-pair", action="store_true", help="bind the registered CPU replay and pinned Apertus base")
    args = ap.parse_args()
    if args.replay_pair and (args.phase != "D" or args.original_slices):
        ap.error("the replay pair uses the frozen candidate for D")
    phase = C.MATCHED_REAL if args.phase == "D" else C.QWEN_PHASE
    manifest = {"version": 1, "phase": phase, "source_manifests": {},
                "software": {k: version(k) for k in ("datasets", "tokenizers", "transformers", "numpy", "torch")}}
    for lang in C.LANGS:
        ref = REPO / f"runs/analysis/phase1/heldout/{lang}.meta.json"
        meta = json.loads(ref.read_text())
        manifest["source_manifests"][lang] = {
            "source": meta["source"], "revision": meta["revision_resolved"]["sha"],
            "shuffle": meta["shuffle"], "original_tokenizer_snapshot": meta["tokenizer_snapshot"],
            "heldout_npz_sha256": meta["npz_sha256"],
        }
    if args.phase == "E":
        manifest["cpu_model_check"], manifest["pools"] = verify_qwen(args.root)
        manifest["revision"] = C.QWEN_REVISION
    else:
        manifest["slices"] = verify_r30(args.root)
        if args.original_slices:
            original = json.loads(args.original_slices.read_text())
            if original != manifest["slices"]:
                raise ValueError("independent historical training slice digests differ")
            manifest["historical_authentication"] = "independent-original-slice-digests"
        else:
            manifest["historical_authentication"] = "candidate-only"
        verify_benchmark(args.root / "data/belebele.json")
    manifest["files"] = {str(path): snap.sha(args.root / path) for path in snap.inputs(phase)}
    if args.replay_pair:
        if snap.identity(manifest) != snap.REPLAY_ID:
            raise ValueError("local replay differs from the registered freeze")
        manifest["version"] = 2
        manifest["base"] = {str(snap.APERTUS_BASE / name): snap.sha(args.root / snap.APERTUS_BASE / name)
                            for name in snap.APERTUS_FILES}
        snap.validate_manifest(phase, manifest)
    with args.output.open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
