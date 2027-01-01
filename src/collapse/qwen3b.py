"""Addendum J: Addendum E's protocol at generation 1 with Qwen2.5-3B.

As Addendum G (``src/collapse/qwen05.py``), with a 3B base: CPU prep downloads the pinned base (two weight
shards), checks it against the registered Hub blob IDs and LFS SHA-256s, and replays E's pool preparation into
``families/qwen2.5-3b/data``; every pool file must equal E's frozen snapshot (byte-identical tokenizer). A GPU
``probe`` measures three registered memory plans with the same effective batch and picks the fastest one that
fits. GPU stages ``g0``, ``r1`` and ``a1`` then run as in G under that plan.

Qwen2.5-3B is released under the Qwen Research License (non-commercial research or evaluation use), not
Apache-2.0. No J checkpoint is downloaded or distributed.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from . import config as C
from .qwen05 import cpu_forward, git_blob, sha256  # family-agnostic helpers

PHASE = C.QWEN3B_PHASE
GPU_STAGES = ("g0", "r1", "a1")

FAMILY = Path("families") / C.PHASES[PHASE].model
E_FAMILY = Path("families") / C.PHASES[C.QWEN_PHASE].model
SHARDS = {"model-00001-of-00002.safetensors": (3_968_658_944,
                                               "f9558df91d3b89b4826e4db37439edb52f1d62a4fd602685013e7ca6b9f60f8f"),
          "model-00002-of-00002.safetensors": (2_203_268_048,
                                               "51410930d5cf19a998fdb17ef0c46e4d9ace72c97a975a3331395a8a500f5edb")}
BASE_FILES = (*SHARDS, "model.safetensors.index.json", "config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "vocab.json", "merges.txt")
# Git blob IDs at the pinned revision (Hub tree). The five tokenizer/generation blobs equal E's pinned 1.5B ones.
BLOBS = {"model.safetensors.index.json": "38047c6284a25427043f0ab040f623a2a20dd093",
         "config.json": "acd0065677f7999d568f327c94188adbbcb6e158",
         "generation_config.json": "cbbb3133034e192527e5321b4c679154e4819ab8",
         "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
         "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
         "tokenizer_config.json": "ba7e4c5637b9732dadcd66286ce48334e8b31e9e",
         "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569"}
N_PARAMS = 3_085_938_688  # index total_size / 2 (bf16)
LICENSE = {"name": "Qwen RESEARCH LICENSE AGREEMENT", "hub_license": "other", "license_name": "qwen-research",
           "blob": "ed317377ac0abff39f17eec693ce664f4b8152af",
           "sha256": "ef52482bb785733093dc9a2e8edd8e764c77d12d8e9d8f10a80c9b547d32d0f9",
           "use": "non-commercial: research or evaluation purposes only"}
POOL_NAMES = ("train.bin", "train_offsets.npy", "heldout.bin", "heldout_offsets.npy", "heldout_tail.npy",
              "meta.json", "prefix.npy", "wordfreq.json", "heldout_units.npz", "family.json",
              "shared_tail.bin", "shared_tail_offsets.npy")
CONTENT_CHECKED = ("heldout_units.npz", "family.json")  # zip timestamp; summary records that file's hash

# Registered memory plans, in probe order (same effective batch: 64 rows of 2,048 tokens per optimizer step).
PLANS = {"C1": {"grad_ckpt": False, "micro_batch": 2},
         "C2": {"grad_ckpt": False, "micro_batch": 1},
         "C3": {"grad_ckpt": True, "micro_batch": 8}}
PROBE_STEPS = 6
PROBE_PEAK_GIB = 74.0


def e_pool_hashes(e_manifest: dict) -> dict:
    """E's frozen pool hashes mapped onto J's family path (byte-compared files only)."""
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


# ---------------------------------------------------------------- registered rules


def choose_plan(candidates: list[dict]) -> dict | None:
    """Fastest passing candidate (all steps at its own micro-batch, no error, peak reserved <= 74 GiB)."""
    ok = [c for c in candidates if c.get("passed")]
    return max(ok, key=lambda c: c["tok_per_s"]) if ok else None


def candidate_passed(c: dict) -> bool:
    plan = PLANS[c["name"]]
    return (c.get("error") is None and c.get("steps") == PROBE_STEPS and c.get("micro_batch") == plan["micro_batch"]
            and c.get("peak_reserved_gib") is not None and c["peak_reserved_gib"] <= PROBE_PEAK_GIB
            and (c.get("tok_per_s") or 0) > 0)


# ---------------------------------------------------------------- CPU prep


def verify_base(base: Path) -> dict:
    names = sorted(p.name for p in base.iterdir() if p.is_file())
    if names != sorted(BASE_FILES):
        raise ValueError(f"unexpected base file set: {names}")
    for name, blob in BLOBS.items():
        if git_blob((base / name).read_bytes()) != blob:
            raise ValueError(f"{name}: differs from the pinned Hub blob")
    for name, (size, digest) in SHARDS.items():
        if (base / name).stat().st_size != size or sha256(base / name) != digest:
            raise ValueError(f"Qwen2.5-3B weight shard SHA-256 mismatch: {name}")
    index = json.loads((base / "model.safetensors.index.json").read_text())
    if index["metadata"]["total_size"] != 2 * N_PARAMS or set(index["weight_map"].values()) != set(SHARDS):
        raise ValueError("unexpected weight index")
    return {str(FAMILY / "base" / n): sha256(base / n) for n in BASE_FILES}


def prepare_pools(root: Path, inputs: dict, tok, aperture, pq, log=print) -> dict:
    """E's per-variety preparation (G's replay, scripts/prepare_qwen.py main loop) into J's family directory."""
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
    """Byte-compare 51 files with E's snapshot; content-compare units and summaries (registered rule)."""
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
    """Every input a GPU stage reads: the 9 base files and all 61 pool files."""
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

    receipt = {"status": "running", "phase": PHASE, "revision": C.QWEN3B_REVISION, "license": LICENSE}
    base = root / FAMILY / "base"
    snapshot_download(C.MODEL_REGISTRY["qwen2.5-3b"], revision=C.QWEN3B_REVISION, local_dir=base,
                      allow_patterns=list(BASE_FILES))
    receipt["base"] = verify_base(base)
    receipt["cpu_forward"] = cpu_forward(base)
    if receipt["cpu_forward"]["parameters"] != N_PARAMS:
        raise ValueError("unexpected parameter count")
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


# ---------------------------------------------------------------- GPU probe and stages


def verify_inputs(root: Path, snapshot: dict) -> None:
    if snapshot.get("phase") != PHASE or snapshot.get("status") != "verified":
        raise ValueError("not a verified Addendum J snapshot")
    for name, (_, digest) in SHARDS.items():
        if snapshot["base"][str(FAMILY / "base" / name)] != digest:
            raise ValueError("unexpected base weights in snapshot")
    for rel, expected in snapshot["files"].items():
        if sha256(root / rel) != expected:
            raise ValueError(f"staged input changed: {rel}")


def probe_docs(data_root: Path, rows: int, seq_len: int) -> list:
    """English legacy slice-0 documents covering ``rows`` packed rows plus half a step (a fixed, real input)."""
    from . import mix

    need = rows * seq_len + (rows // PROBE_STEPS // 2) * seq_len
    out, n = [], 0
    for doc in mix.real_docs(data_root, "en", 0, C.PHASES[PHASE].tokens_per_gen):
        out.append(doc)
        n += len(doc[0])
        if n >= need:
            return out
    raise ValueError("not enough slice-0 English tokens for the probe")


def probe(root: Path, device: str = "cuda", load_model=None, log=print, docs=None, cuda=None) -> dict:
    """Registered memory probe: C1, C2, C3 in order, 6 optimizer steps each; outputs discarded."""
    import torch

    from .train import train

    cfg0 = C.PHASES[PHASE].train
    rows_per_step = cfg0.global_batch_tokens // cfg0.seq_len
    data_root = root / FAMILY
    if docs is None:
        docs = probe_docs(data_root, PROBE_STEPS * rows_per_step, cfg0.seq_len)
    if load_model is None:
        from transformers import AutoModelForCausalLM

        def load_model(path):
            return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa",
                                                        local_files_only=True)
    if cuda is None:
        cuda = torch.cuda
    t0 = time.time()
    model = load_model(str(root / FAMILY / "base"))
    out = {"load_s": time.time() - t0, "probe_tokens": int(sum(len(d[0]) for d in docs)), "candidates": []}
    for name, plan in PLANS.items():
        model.zero_grad(set_to_none=True)
        if not plan["grad_ckpt"] and getattr(model, "is_gradient_checkpointing", False):
            model.gradient_checkpointing_disable()
        torch._dynamo.reset()
        gc.collect()
        if device == "cuda":
            cuda.empty_cache()
            cuda.reset_peak_memory_stats()
        stamps = []

        def stamp(msg):
            stamps.append((time.time(), msg))
            log(f"[probe {name}] {msg}")

        cand = {"name": name, **plan, "error": None}
        t1 = time.time()
        try:
            res = train(model, docs, replace(cfg0, **plan), seed=0, device=device, log=stamp)
            cand.update(steps=res["steps"], micro_batch=res["micro_batch"], first_loss=res["first_loss"])
        except Exception as exc:  # OOM at micro 1, compile failure, ...
            cand.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", micro_batch=None, steps=None)
        cand["wall_s"] = time.time() - t1
        steps_logged = [(t, m) for t, m in stamps if m.startswith("step ")]
        if cand["error"] is None and len(steps_logged) >= 2:
            dt = steps_logged[-1][0] - steps_logged[0][0]
            cand["tok_per_s"] = (cand["steps"] - 1) * cfg0.global_batch_tokens / dt if dt > 0 else None
        else:
            cand["tok_per_s"] = None
        cand["oom_fallback"] = any("OOM" in m for _, m in stamps)
        if device == "cuda":
            cand["peak_reserved_gib"] = cuda.max_memory_reserved() / 2**30
            cand["peak_allocated_gib"] = cuda.max_memory_allocated() / 2**30
        else:
            cand["peak_reserved_gib"] = cand["peak_allocated_gib"] = 0.0
        cand["passed"] = candidate_passed(cand)
        out["candidates"].append(cand)
        log(f"[probe] {json.dumps(cand)}")
    chosen = choose_plan(out["candidates"])
    out["chosen"] = None if chosen is None else {"name": chosen["name"], **PLANS[chosen["name"]],
                                                 "tok_per_s": chosen["tok_per_s"]}
    return out


def check_plan(plan: dict) -> dict:
    """The run-time memory plan must be exactly one registered candidate."""
    name = plan.get("name")
    if name not in PLANS or {k: plan.get(k) for k in PLANS[name]} != PLANS[name]:
        raise ValueError(f"unregistered memory plan: {plan}")
    return PLANS[name]


def apply_plan(plan: dict) -> C.Phase:
    """Install the chosen plan into the registered phase (same lr, batch, schedule; recorded in train.json)."""
    reg = C.PHASES[PHASE]
    new = replace(reg, train=replace(reg.train, **check_plan(plan)))
    keep = {k: v for k, v in asdict(new.train).items() if k not in ("grad_ckpt", "micro_batch")}
    if keep != {k: v for k, v in asdict(reg.train).items() if k not in ("grad_ckpt", "micro_batch")}:
        raise AssertionError("memory plan changed the recipe")
    C.PHASES[PHASE] = new
    return new


def run_stage(root: Path, stage: str, seed: int, plan: dict, device: str = "cuda", commit=lambda: None,
              log=print, **kw) -> dict:
    """``g0``: shared generation 0 (A lineage, samples all varieties). ``r1``: R1 from the base.
    ``a1``: A1 from the base on that seed's generation-0 samples. ``plan``: the probe-chosen memory plan."""
    from .chain import gen_dir, run_cell

    phase = apply_plan(plan)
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
