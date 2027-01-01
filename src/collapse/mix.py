"""Builds the training documents for one (arm, generation).

A document is (tokens, loss_start): loss counts only from index loss_start on, so the
real 32-token prefix of a synthetic sample is context, never a training target.
Budgets count loss tokens, so every arm trains on exactly tokens_per_gen targets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config as C
from .data import read_docs, slice_doc_range

Doc = tuple[np.ndarray, int]


def save_synth(path: Path, docs: list[Doc], capped: list[bool] | np.ndarray | None = None) -> None:
    """Save documents and, when known, their generation-cap flags.

    Flags describe generation before final budget trimming. Omit them when unknown
    rather than claiming that legacy/generated-elsewhere documents were uncapped.
    """
    metadata = {}
    if capped is not None:
        flags = np.asarray(capped, dtype=np.bool_)
        if flags.shape != (len(docs),):
            raise ValueError("capped must contain one boolean per document")
        metadata["capped"] = flags
    path.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(d) for d, _ in docs], dtype=np.int64)
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    flat = np.concatenate([d for d, _ in docs]).astype(np.uint32) if docs else np.zeros(0, np.uint32)
    np.savez(path, tokens=flat, offsets=offsets, loss_start=np.array([s for _, s in docs], np.int64), **metadata)


def load_synth(path: Path, *, with_capped: bool = False) -> list[Doc] | tuple[list[Doc], np.ndarray | None]:
    """Load training docs; optionally return cap flags (None for legacy files).

    The default return type stays unchanged for packing, mixing and text stats.
    Historical appended EOS tokens cannot reveal whether generation was capped.
    """
    with np.load(path) as z:
        flat, off, ls = z["tokens"], z["offsets"], z["loss_start"]
        docs = [(flat[off[i]:off[i + 1]], int(ls[i])) for i in range(len(ls))]
        if with_capped:
            return docs, z["capped"] if "capped" in z else None
    return docs


def loss_tokens(docs: list[Doc]) -> int:
    return sum(len(d) - s for d, s in docs)


def take_budget(docs: list[Doc], budget: int) -> list[Doc]:
    """Prefix of docs whose loss tokens reach budget; the last doc is truncated."""
    out, n = [], 0
    for d, s in docs:
        if n >= budget:
            break
        room = budget - n
        if len(d) - s > room:
            d = d[: s + room]
        out.append((d, s))
        n += len(d) - s
    return out


def real_docs(root: Path, lang: str, g: int, tokens_per_gen: int, *,
              policy: str = "legacy") -> list[Doc]:
    """Generation g's fresh real slice under an explicitly versioned boundary policy.

    Historical callers keep identical ranges. The two-slice sweep policy checks
    actual offsets at runtime; metadata alone cannot prove a remote pool survives.
    """
    if policy == C.R120M_SLICE_POLICY:
        if g != 1:
            raise ValueError(f"{lang} {policy}: only generation 1 is defined")
        size = C.real_slice_tokens(lang)  # legacy 30M slice
        flat, off = read_docs(root / "data" / lang / "train")
        first, last = C.R120M_LEGACY_SLICES
        if int(off[-1]) < (last + 1) * size:
            raise ValueError(f"{lang} {policy}: pool has {int(off[-1]):,} tokens, need {(last + 1) * size:,}")
        a = slice_doc_range(off, first, size)[0]
        b = slice_doc_range(off, last, size)[1]
        return [(np.asarray(flat[off[i]:off[i + 1]]), 0) for i in range(a, b)]
    size = C.real_slice_tokens(lang, tokens_per_gen, policy=policy)
    flat, off = read_docs(root / "data" / lang / "train")
    limit = C.SHARE_SWEEP_SLICES if policy == C.SHARE_SWEEP_SLICE_POLICY else None
    try:
        a, b = slice_doc_range(off, g, size, max_slices=limit)
    except ValueError as exc:
        raise ValueError(f"{lang} {policy}: {exc}") from exc
    return [(np.asarray(flat[off[i]:off[i + 1]]), 0) for i in range(a, b)]


def synth_path(gen_dir: Path, lang: str) -> Path:
    return gen_dir / f"synth_{lang}.npz"


def build(root: Path, arm: C.Arm, g: int, tokens_per_gen: int, prev_dirs: list[Path],
          rng: np.random.Generator) -> dict[str, list[Doc]]:
    """Training docs per language for generation g.

    prev_dirs[k] is generation k's directory for this arm's lineage (k < g); the last
    one holds the synthetic set produced by the previous model.
    """
    out: dict[str, list[Doc]] = {}
    for lang in C.LANGS:
        budget = int(arm.shares[lang] * tokens_per_gen)
        if g == 0 or arm.synthetic == "none" or (arm.synthetic == "en_only" and lang != "en"):
            docs = real_docs(root, lang, g, tokens_per_gen, policy=arm.real_slice_policy)
        elif arm.accumulate:
            pool = real_docs(root, lang, 0, tokens_per_gen, policy=arm.real_slice_policy)
            for d in prev_dirs:
                pool += load_synth(synth_path(d, lang))
            docs = [pool[i] for i in rng.permutation(len(pool))]
        else:
            synth = load_synth(synth_path(prev_dirs[-1], lang))
            n_real = int(round(arm.real_fraction * budget))
            if n_real:
                real = take_budget(real_docs(root, lang, g, tokens_per_gen, policy=arm.real_slice_policy), n_real)
                synth = take_budget(synth, budget - loss_tokens(real))
                docs = real + synth
            else:
                docs = synth
        picked = take_budget(docs, budget)
        got = loss_tokens(picked)
        if got < 0.98 * budget:
            raise ValueError(f"{arm.name} gen {g} {lang}: only {got:,} of {budget:,} tokens available")
        out[lang] = picked
    return out


def sample_budget(arm: C.Arm, tokens_per_gen: int, overshoot: float = 1.05) -> dict[str, int]:
    """Synthetic loss tokens the model of this arm must produce per language."""
    return {lang: int(arm.shares[lang] * tokens_per_gen * overshoot) for lang in arm.samples_langs()}
