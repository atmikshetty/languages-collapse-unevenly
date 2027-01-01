"""Addendum I: Addendum G's Qwen2.5-0.5B trajectories through generation 5.

Generations 0 and 1 are G's cells, copied in after their hashes are checked against G's collection receipt (A1
weights are decoded from G's lossless delta archives). GPU stages per seed:
``s1`` (sample from G's A1), ``a2``..``a4`` (train A_g from base on A_{g-1}'s samples, evaluate, sample), ``a5``
(train and evaluate) and ``r2``..``r5`` (R_g from base on legacy real slice g). G's pools are replayed and checked
exactly as in G, then ``train.bin`` is extended to Phase 1's six slices with a byte-prefix check.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from . import config as C
from . import qwen05 as G

PHASE = C.QWEN05LONG_PHASE
G_PHASE = C.QWEN05_PHASE
FAMILY = G.FAMILY
POOL_SLICES = C.MAX_GENERATIONS + 1  # Phase 1's pool: one legacy slice per generation 0..5
STAGES = ("s1", "a2", "a3", "a4", "a5", "r2", "r3", "r4", "r5")
# Files copied from G's cells (relative to G's model directory).
G_CELL_FILES = ("train.json", "done.json", "eval.json")
G_CKPT_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", "model.safetensors")
INPUTS = Path("inputs")  # where G's files are placed before they are checked and copied in


def g_cells(seed: int) -> dict[str, str]:
    """G's cells per seed: key -> directory relative to the model directory."""
    return {"g0": f"gen0-default-s{seed}", "A1": f"A-s{seed}/gen1", "R1": f"R-s{seed}/gen1"}


def g_input_files(seed: int) -> list[str]:
    """Paths (relative to the model directory) of every G file I installs for one seed."""
    cells = g_cells(seed)
    out = [f"{d}/{n}" for d in cells.values() for n in G_CELL_FILES]
    out += [f"{cells['A1']}/ckpt/{n}" for n in G_CKPT_FILES]
    return out


def run_base(root: Path, phase: str = PHASE) -> Path:
    p = C.PHASES[phase]
    return root / "runs" / p.run_name / p.model


# ---------------------------------------------------------------- CPU prep


def slice_tokens(lang: str) -> int:
    return C.real_slice_tokens(lang)


def extend_pools(root: Path, inputs: dict, tok, pq, log=print) -> dict:
    """Replay each variety's pinned stream with Phase 1's six-slice pool into a scratch family directory, require it
    to begin with G's verified three-slice pool byte for byte, and install only the extended train pool."""
    import numpy as np

    from . import data

    scratch = root / "scratch-extend" / FAMILY
    out = {}
    for lang, src in C.SOURCES.items():
        item = inputs[lang]
        stream = pq.source_rows(root, lang, src, item["revision"])
        docs, units = pq.retokenize(stream, item["original"], tok, None)
        need = POOL_SLICES * slice_tokens(lang)
        prepared = data.prepare_language(lang, scratch, tok, stream=stream, fixed_heldout=(docs, units["tail"]),
                                         pool_tokens=need, log=log)
        if prepared["train_tokens"] < need:
            raise ValueError(f"{lang}: six-slice pool short ({prepared['train_tokens']:,} < {need:,})")
        new, old = scratch / "data" / lang, root / FAMILY / "data" / lang
        old_bin, new_bin = (old / "train.bin").read_bytes(), (new / "train.bin").read_bytes()
        old_off, new_off = np.load(old / "train_offsets.npy"), np.load(new / "train_offsets.npy")
        if new_bin[:len(old_bin)] != old_bin or not np.array_equal(new_off[:len(old_off)], old_off):
            raise ValueError(f"{lang}: six-slice pool does not begin with G's three-slice pool")
        for name in ("heldout.bin", "heldout_offsets.npy", "prefix.npy", "heldout_tail.npy"):
            if G.sha256(new / name) != G.sha256(old / name):
                raise ValueError(f"{lang}: replay differs from G's pool in {name}")
        rec = {"three_slice": {n: G.sha256(old / n) for n in ("train.bin", "train_offsets.npy")},
               "three_slice_tokens": int(old_off[-1]), "three_slice_docs": len(old_off) - 1}
        del old_bin, new_bin
        for name in ("train.bin", "train_offsets.npy"):
            shutil.copyfile(new / name, old / name)
        rec.update(six_slice={n: G.sha256(old / n) for n in ("train.bin", "train_offsets.npy")},
                   six_slice_tokens=int(new_off[-1]), six_slice_docs=len(new_off) - 1, slice_tokens=slice_tokens(lang),
                   needed_tokens=need, scratch_meta=prepared)
        (old / "extension_I.json").write_text(json.dumps(rec, indent=2))
        out[lang] = rec
        log(f"[extend] {lang} {rec['three_slice_tokens']:,} -> {rec['six_slice_tokens']:,} tokens")
    return out


def install_g_inputs(root: Path, g_hashes: dict, seeds, log=print) -> dict:
    """Copy G's uploaded cells into I's run directory; decode A1 weights; check every file against G's receipt."""
    from .acl_checkpoint import reconstruct

    base_w = root / FAMILY / "base/model.safetensors"
    g_prefix = f"runs/{C.PHASES[G_PHASE].run_name}/{C.PHASES[G_PHASE].model}/"
    dest_base = run_base(root)
    out = {}
    for seed in seeds:
        for rel in g_input_files(seed):
            expected = g_hashes[g_prefix + rel]
            dest = dest_base / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith("model.safetensors"):
                src = root / INPUTS / (rel + ".xor.gz")
                part = dest.with_name(dest.name + ".partial")
                with part.open("wb") as f:
                    got = reconstruct(src, base_w, f)
                if got != expected or G.sha256(part) != expected:
                    raise ValueError(f"decoded A1 weights differ from G's receipt: {rel}")
                part.rename(dest)
            else:
                shutil.copyfile(root / INPUTS / rel, dest)
                if G.sha256(dest) != expected:
                    raise ValueError(f"installed G file differs from G's receipt: {rel}")
            out[str(dest.relative_to(root))] = expected
        log(f"[install] seed {seed}: {len(g_input_files(seed))} G files verified")
    return out


def immutable_inputs(root: Path, installed: dict) -> dict:
    """Files GPU stages read and must not change: base, pools (extended train), and installed G files except
    the A1 done.json (rewritten when s1 adds A1's samples)."""
    files = G.snapshot_files(root)
    files.update({k: v for k, v in installed.items() if not (k.endswith("done.json") and "/A-s" in k)})
    return files


def prepare(root: Path, payload: dict, pq, log=print) -> dict:
    """Full CPU data preparation; status 'verified' only if every check passed."""
    import io

    import numpy as np
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from . import data

    receipt = {"status": "running", "phase": PHASE, "revision": C.QWEN05_REVISION}
    base = root / FAMILY / "base"
    snapshot_download(C.MODEL_REGISTRY["qwen2.5-0.5b"], revision=C.QWEN05_REVISION, local_dir=base,
                      allow_patterns=list(G.BASE_FILES))
    receipt["base"] = G.verify_base(base)
    receipt["cpu_forward"] = G.cpu_forward(base)
    log(f"[prep] base verified {receipt['cpu_forward']}")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    ap = payload["aperture"]
    snapshot_download(ap["repo"], revision=ap["revision"],
                      allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"])
    aperture = AutoTokenizer.from_pretrained(ap["repo"], revision=ap["revision"], local_files_only=True, token=False)

    def inputs():
        return {lang: {"revision": payload["heldout"][lang]["revision"],
                       "original": np.load(io.BytesIO(payload["heldout"][lang]["npz"]))} for lang in C.LANGS}

    t0 = time.time()
    receipt["pools"] = G.prepare_pools(root, inputs(), tok, aperture, pq, log=log)
    if not (root / FAMILY / "data/belebele.json").exists():
        from datasets import load_dataset

        bb = payload["belebele"]
        rows = {lang: load_dataset(bb["dataset"], cfg, split="test", revision=bb["dataset_revision"], token=False)
                for lang, cfg in C.BELEBELE.items()}
        data.prepare_belebele(root / FAMILY, rows_by_lang=rows)
    receipt["g_checks"] = G.check_pools(root, payload["e_manifest"], payload["e_units"], payload["e_audit"])
    receipt["g_replay_s"] = time.time() - t0
    t1 = time.time()
    receipt["extension"] = extend_pools(root, inputs(), tok, pq, log=log)
    receipt["extension_s"] = time.time() - t1
    receipt["installed"] = install_g_inputs(root, payload["g_hashes"], payload["seeds"], log=log)
    receipt["files"] = immutable_inputs(root, receipt["installed"])
    receipt["status"] = "verified"
    (root / "prep_receipt_I.json").write_text(json.dumps(receipt, indent=2))
    return receipt


# ---------------------------------------------------------------- GPU stages


def verify_inputs(root: Path, snapshot: dict, seed: int) -> None:
    """Base, pools and this seed's installed G files must equal the frozen snapshot."""
    if snapshot.get("phase") != PHASE or snapshot.get("status") != "verified":
        raise ValueError("not a verified Addendum I snapshot")
    if snapshot["base"][str(FAMILY / "base/model.safetensors")] != G.WEIGHTS_SHA:
        raise ValueError("unexpected base weights in snapshot")
    for rel, expected in snapshot["files"].items():
        if rel.startswith("runs/") and f"-s{seed}/" not in rel:
            continue  # another seed's installed G files
        if G.sha256(root / rel) != expected:
            raise ValueError(f"staged input changed: {rel}")


def run_stage(root: Path, stage: str, seed: int, device: str = "cuda", commit=lambda: None, log=print,
              **kw) -> dict:
    from . import mix
    from .chain import gen_dir, run_cell

    phase = C.PHASES[PHASE]
    if seed not in phase.seeds or stage not in STAGES:
        raise ValueError("unregistered stage or seed")
    g = 1 if stage == "s1" else int(stage[1])
    arm = "R" if stage.startswith("r") else "A"
    if arm == "A":
        prev = gen_dir(root, phase, C.ARMS["A"], seed, g - 1)
        if stage == "s1":
            d = gen_dir(root, phase, C.ARMS["A"], seed, 1)
            if not ((d / "train.json").is_file() and (d / "ckpt/model.safetensors").is_file()):
                raise ValueError("G's A1 cell is not installed; s1 must never retrain A1")
        elif not all(mix.synth_path(prev, lang).is_file() for lang in C.LANGS) or not (prev / "done.json").is_file():
            raise ValueError(f"A{g - 1} has not completed with samples")
    records = run_cell(root, PHASE, arm, seed, device=device, commit=commit, log=log, min_gen=g, max_gen=g, **kw)
    if [r["gen"] for r in records] != [g]:
        raise ValueError(f"expected exactly generation {g}, got {[r['gen'] for r in records]}")
    out = {"records": records, "gen": g, "arm": arm}
    d = gen_dir(root, phase, C.ARMS[arm], seed, g)
    if (d / "vllm_finish.json").is_file():
        out["vllm_finish"] = json.loads((d / "vllm_finish.json").read_text())
    return out


# ---------------------------------------------------------------- remote bodies
