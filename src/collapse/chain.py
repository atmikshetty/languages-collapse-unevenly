"""Runs one cell (phase, arm, seed): gen 0 .. G, resumable from the files on disk.

Directory layout under ``root/runs/<phase>/<model>/``:
- ``gen0-<shares_id>-s<seed>/``: shared generation 0 (real data) for every arm with those shares.
- ``<arm>-s<seed>/gen<g>/``: later generations of one arm.
Each generation dir holds ``ckpt/`` (bf16), ``eval.json``, ``synth_<lang>.npz`` when the
model samples, ``synth_stats.json`` and ``done.json`` (with timings). A dir with
``done.json`` is never recomputed.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import config as C
from . import mix, textstats
from .data import load_wordfreq


_LOCAL_BASE = (C.QWEN_PHASE, C.MATCHED_REAL, C.QWEN05_PHASE,
               C.QWEN05LONG_PHASE, C.QWEN3B_PHASE)  # pinned local base, local files only


def gen_dir(root: Path, phase: C.Phase, arm: C.Arm, seed: int, g: int) -> Path:
    base = root / "runs" / phase.run_name / phase.model
    if g == 0:
        return base / f"gen0-{arm.shares_id}-s{seed}"
    return base / f"{arm.name}-s{seed}" / f"gen{g}"


def langs_to_sample(phase: C.Phase, arm: C.Arm, g: int) -> tuple[str, ...]:
    if g >= phase.generations:
        return ()
    if g == 0:  # gen 0 is shared, so sample what any arm with these shares needs
        need: set[str] = set()
        for name in phase.arms:
            other = C.ARMS[name]
            if other.shares_id == arm.shares_id:
                need.update(other.samples_langs())
        return tuple(lang for lang in C.LANGS if lang in need)
    return arm.samples_langs()


def synth_stats(root: Path, d: Path, langs, tok, g: int, tokens_per_gen: int) -> dict:
    """Compare generated text with a finite real reference from legacy slice g + 1.

    The loop targets the generated word count. The reference may run out first
    or overshoot on its last document. Historical outputs omit its word count.
    This slice is used only for corpus statistics, independently of training.
    """
    out = {}
    for lang in langs:
        docs = mix.load_synth(mix.synth_path(d, lang))
        texts = tok.batch_decode([x[s:].tolist() for x, s in docs], skip_special_tokens=True)
        n_words = sum(len(textstats.words(t)) for t in texts)
        real = mix.take_budget(mix.real_docs(root, lang, g + 1, tokens_per_gen), mix.loss_tokens(docs) * 2)
        ctrl_texts, cw = [], 0
        for t in tok.batch_decode([x.tolist() for x, _ in real], skip_special_tokens=True):
            if cw >= n_words:
                break
            ctrl_texts.append(t)
            cw += len(textstats.words(t))
        rare = textstats.rare_vocab(load_wordfreq(root, lang))
        out[lang] = textstats.corpus_stats(texts, lang, rare, textstats.count_words(ctrl_texts))
        with open(d / f"samples_{lang}.jsonl", "w") as f:  # human-readable samples for the paper / blog
            for (x, s_), text in list(zip(docs, texts))[:300]:
                f.write(json.dumps({"prefix": tok.decode(x[:s_], skip_special_tokens=True), "continuation": text},
                                   ensure_ascii=False) + "\n")
    return out


def run_sampler(ckpt: Path, root: Path, d: Path, budgets: dict, seed: int, g: int, cfg: C.SampleCfg) -> None:
    cmd = [sys.executable, "-m", "collapse.sample", "--ckpt", str(ckpt), "--root", str(root),
           "--out", str(d), "--budgets", json.dumps(budgets), "--seed", str(seed), "--gen", str(g),
           "--cfg", json.dumps(asdict(cfg))]
    subprocess.run(cmd, check=True, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})


def run_cell(root: Path, phase_name: str, arm_name: str, seed: int, device: str = "cuda",
             load_model=None, load_tok=None, sampler=None, commit=lambda: None, log=print,
             max_gen: int | None = None, native_recipe: bool = False,
             base_override: str | Path | None = None, min_gen: int | None = None) -> list[dict]:
    """Run or resume every generation of one cell. Returns the done.json records.

    ``base_override`` (Addendum F only) replaces the base checkpoint for every reset-to-base
    generation with a local pre-exposed checkpoint; all other behavior is unchanged.

    ``min_gen`` (Addendum I only) starts at that generation: earlier generations are taken as complete
    and only enter the lineage; they are never recomputed. Default None keeps the old behavior.
    """
    import torch

    phase, arm = C.PHASES[phase_name], C.ARMS[arm_name]
    if native_recipe:
        if phase.name != C.MATCHED_REAL:
            raise ValueError("native replay applies only to the registered real pair")
        phase = replace(phase, run=phase.name + "/native", train=C.PHASES["p2gate-native-v1"].train)
    model_id = C.MODEL_REGISTRY.get(phase.model, phase.model)
    if load_model is None:
        from transformers import AutoModelForCausalLM

        def load_model(path):
            kwargs = {"local_files_only": True} if phase.name in _LOCAL_BASE else {}
            return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa", **kwargs)
    if load_tok is None:
        from transformers import AutoTokenizer

        def load_tok(path):
            kwargs = {"local_files_only": True} if phase.name in _LOCAL_BASE else {}
            return AutoTokenizer.from_pretrained(path, **kwargs)
    base = root / "families" / phase.model / "base" if phase.name in _LOCAL_BASE else model_id
    if (base_override is not None) != (phase.name in C.EXPOSURE_ALL_PHASES):  # F's phases plus Addendum H's
        raise ValueError("a base override is required for, and only for, Addendum F phases")
    if base_override is not None:
        base = Path(base_override)
    tok = load_tok(str(base))
    if phase.name in _LOCAL_BASE and (arm_name not in phase.arms or seed not in phase.seeds):
        raise ValueError("arm/seed outside registered design")
    data_root = root
    if phase.name in (C.QWEN_PHASE, C.QWEN05_PHASE, C.QWEN05LONG_PHASE, C.QWEN3B_PHASE):
        data_root = root / "families" / phase.model
        # Addendum G reuses E's pools: the 0.5B tokenizer files are byte-identical to E's pinned ones.
        pool_model = C.MODEL_REGISTRY["qwen2.5-1.5b"]
        for lang in C.LANGS:
            meta = json.loads((data_root / "data" / lang / "family.json").read_text())
            if (meta.get("revision") != C.QWEN_REVISION or meta["model_id"] != pool_model
                    or meta["eos_id"] != tok.eos_token_id):
                raise ValueError(f"{lang}: unexpected family data")
            with np.load(data_root / "data" / lang / "heldout_units.npz") as units:
                if not {"n_bytes", "tail", "text_sha1", "n_targets", "stream_index", "truncated",
                        "shared_tail_bytes", "shared_tail_sha256"}.issubset(units.files):
                    raise ValueError(f"{lang}: missing Qwen endpoint denominators or common windows")
    records = []
    lineage: list[Path] = []
    last = phase.generations if max_gen is None else min(phase.generations, max_gen)
    # Reset-to-base R1 consumes no teacher; Addendum G runs its R1 as a separate job.
    first = 1 if phase.name == C.MATCHED_REAL or (phase.name in (C.QWEN05_PHASE, C.QWEN3B_PHASE)  # J as G
                                                  and arm.synthetic == "none") else 0
    if min_gen is not None:
        if phase.name != C.QWEN05LONG_PHASE or not 1 <= min_gen <= last:
            raise ValueError("min_gen applies only to Addendum I generations 1..last")
        for k in range(first, min_gen):  # earlier generations: lineage only (Addendum I)
            lineage.append(gen_dir(root, phase, arm, seed, k))
        if arm.synthetic != "none" and not (lineage[-1] / "done.json").exists():
            raise ValueError("min_gen: the previous generation of this lineage has not completed")
        first = min_gen
    for g in range(first, last + 1):
        d = gen_dir(root, phase, arm, seed, g)
        d.mkdir(parents=True, exist_ok=True)
        train_rec = d / "train.json"
        langs = langs_to_sample(phase, arm, g)
        need_sample = [lang for lang in langs if not mix.synth_path(d, lang).exists()]
        if train_rec.exists() and not need_sample and (d / "done.json").exists():
            records.append(json.loads((d / "done.json").read_text()))
            lineage.append(d)
            continue
        t0 = time.time()
        if train_rec.exists():  # stage 1 already done (e.g. a later phase now needs this gen's samples)
            t = json.loads(train_rec.read_text())
        else:
            t = {"gen": g, "arm": arm.name if g else f"gen0-{arm.shares_id}", "seed": seed,
                 "phase": phase.name, "run": phase.run_name, "model": phase.model,
                 "train_cfg": asdict(phase.train), "tokens_per_gen": phase.tokens_per_gen}
            rng = np.random.default_rng([seed, g, sum(map(ord, arm.name))])
            docs_by_lang = mix.build(data_root, arm, g, phase.tokens_per_gen, lineage, rng)
            t["mix_counts"] = {lang: {"docs": len(v), "loss_tokens": mix.loss_tokens(v),
                                      "real_docs": sum(1 for _, s in v if s == 0),
                                      "real_loss_tokens": sum(len(x) - s for x, s in v if s == 0)}
                               for lang, v in docs_by_lang.items()}
            if phase.name == C.MATCHED_REAL:
                native = C.PHASES["p2gate-native-v1"]
                archive = gen_dir(root, native, arm, seed, g) / "train.json"
                original = json.loads(archive.read_text())
                if t["mix_counts"] != original["mix_counts"]:
                    raise ValueError("matched R30 input counts differ from the original real slice")
            docs = [x for v in docs_by_lang.values() for x in v]
            init = lineage[-1] / "ckpt" if (arm.chained and g >= 1) else base
            t["init"] = model_id if phase.name == C.MATCHED_REAL else str(init)
            if phase.name == C.MATCHED_REAL:
                t["base_revision"] = C.APERTUS_REPLAY_REVISION
            model = load_model(str(init))
            t["load_s"] = time.time() - t0
            from .train import train

            t1 = time.time()
            t["train"] = train(model, docs, phase.train, seed=seed * 100 + g, device=device, log=log)
            t["train_s"] = time.time() - t1
            del docs, docs_by_lang
            t2 = time.time()
            from .evaluate import evaluate

            ev = evaluate(model, tok, data_root, device=device)
            (d / "eval.json").write_text(json.dumps(ev))
            t["eval_s"] = time.time() - t2
            t["eval_summary"] = {lang: {k: ev[lang][k] for k in ("nll", "nll_tail", "nll_head")}
                                 | {"bb_nll": ev[lang]["belebele"]["passage_nll"],
                                    "bb_acc": ev[lang]["belebele"]["acc"]}
                                 for lang in ev}
            log(f"[{t['arm']} g{g}] eval {json.dumps(t['eval_summary'])}")
            ckpt = d / "ckpt"
            model.to(torch.bfloat16).save_pretrained(ckpt, safe_serialization=True)
            tok.save_pretrained(ckpt)
            del model
            torch._dynamo.reset()  # compiled graphs can pin weights; vLLM needs the memory next
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
                t["gpu_free_gib_before_sample"] = torch.cuda.mem_get_info()[0] / 2**30
            train_rec.write_text(json.dumps(t, indent=2))
            commit()
        if need_sample:
            t3 = time.time()
            budgets = {lang: int(arm.shares[lang] * phase.tokens_per_gen * 1.02) for lang in need_sample}
            fn = run_sampler if sampler is None else sampler
            fn(d / "ckpt", data_root, d, budgets, seed, g, phase.sample)
            if (d / "sample_stats.json").exists():
                t.setdefault("sample", {}).update(json.loads((d / "sample_stats.json").read_text()))
            t["sample_s"] = t.get("sample_s", 0) + time.time() - t3
            commit()
        if langs and not (d / "synth_stats.json").exists() or need_sample:
            t4 = time.time()
            stats = synth_stats(data_root, d, langs, tok, g, phase.tokens_per_gen)
            (d / "synth_stats.json").write_text(json.dumps(stats, indent=2))
            t["synth_stats"] = stats
            t["stats_s"] = time.time() - t4
        t["total_s"] = t.get("total_s", 0) + time.time() - t0
        (d / "done.json").write_text(json.dumps(t, indent=2))
        commit()
        log(f"[{t['arm']} g{g}] done in {t['total_s']:.0f}s")
        records.append(t)
        lineage.append(d)
    return records
