"""Per-language evaluation of one checkpoint.

- held-out NLL: token-weighted mean over real held-out docs, plus the same over the
  pre-registered tail slice (bottom 10% typicality) and the head (the rest).
- Belebele passage NLL: identical passages in every language, so values compare across languages.
- Belebele accuracy: pick the answer with the highest mean token log-probability.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .data import document_start_id, read_docs
from .losses import hidden_states, token_nll


POSITION_BUCKETS = ((1, 32), (33, 128), (129, 256), (257, 545), (546, 1024))


def _eos_ids(model, eos_token_id=None) -> tuple[int, ...]:
    value = eos_token_id if eos_token_id is not None else model.config.eos_token_id
    if isinstance(value, (int, np.integer)):
        value = [value]
    if not value or any(not isinstance(i, (int, np.integer)) or i < 0 for i in value):
        raise ValueError("position metrics require a nonempty set of EOS token IDs")
    return tuple(sorted(set(int(i) for i in value)))


def _position_record(losses: np.ndarray, targets: np.ndarray, eos_ids: tuple[int, ...]) -> dict:
    """CPU reductions of existing token losses; targets start at document index 1."""
    eos = np.isin(targets, eos_ids)
    eos_losses = np.where(eos, losses, 0.0)
    slices = [slice(lo - 1, hi) for lo, hi in POSITION_BUCKETS]
    return {
        "bucket_sum": [float(losses[s].sum(dtype=np.float64)) for s in slices],
        "bucket_n": [len(targets[s]) for s in slices],
        "bucket_eos_sum": [float(eos_losses[s].sum(dtype=np.float64)) for s in slices],
        "bucket_eos_n": [int(eos[s].sum()) for s in slices],
        "content_sum": float(losses[~eos].sum(dtype=np.float64)),
        "content_n": int((~eos).sum()),
        "eos_sum": float(losses[eos].sum(dtype=np.float64)),
        "eos_n": int(eos.sum()),
    }


def doc_nll(model, docs: list[np.ndarray], device: str, batch: int = 16) -> list[tuple[float, int]]:
    """(sum NLL, n targets) per doc; doc[0] is BOS and is never a target."""
    return _doc_nll(model, docs, device, batch)[0]


@torch.no_grad()
def _doc_nll(model, docs: list[np.ndarray], device: str, batch: int = 16,
             *, eos_ids: tuple[int, ...] = ()) -> tuple[list[tuple[float, int]], list[dict]]:
    """Shared scorer; a nonempty EOS set enables CPU-only loss decomposition."""
    if eos_ids and any(not 2 <= len(d) <= POSITION_BUCKETS[-1][1] + 1 for d in docs):
        raise ValueError("position metrics require 1-1024 targets per document")
    out = []
    order = np.argsort([-len(d) for d in docs])
    res: dict[int, tuple[float, int]] = {}
    details = {}
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        L = max(len(docs[j]) for j in idx)
        x = torch.zeros(len(idx), L, dtype=torch.long)
        m = torch.zeros(len(idx), L, dtype=torch.long)
        for r, j in enumerate(idx):
            d = torch.as_tensor(np.asarray(docs[j], dtype=np.int64))
            x[r, :len(d)] = d
            m[r, :len(d)] = 1
        x, m = x.to(device), m.to(device)
        tgt = x[:, 1:].masked_fill(m[:, 1:] == 0, -100)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            h = hidden_states(model, x, m)
            nll = token_nll(model, h[:, :-1], tgt, grad=False)
        cpu_nll = nll.cpu().numpy() if eos_ids else None
        for r, j in enumerate(idx):
            res[int(j)] = (float(nll[r].sum()), int(m[r, 1:].sum()))
            if cpu_nll is not None:
                targets = np.asarray(docs[j])[1:]
                details[int(j)] = _position_record(cpu_nll[r, :len(targets)], targets, eos_ids)
        del h, nll
    for j in range(len(docs)):
        out.append(res[j])
    return out, [details[j] for j in range(len(docs))] if eos_ids else []


def _mean(pairs) -> float:
    s = sum(p[0] for p in pairs)
    n = sum(p[1] for p in pairs)
    return s / n if n else float("nan")


def heldout(model, root: Path, lang: str, device: str, *, position_metrics: bool = False,
            eos_token_id=None) -> dict:
    flat, off = read_docs(root / "data" / lang / "heldout")
    docs = [np.asarray(flat[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
    tail = np.load(root / "data" / lang / "heldout_tail.npy")
    if position_metrics:
        eos_ids = _eos_ids(model, eos_token_id)
        pairs, details = _doc_nll(model, docs, device, eos_ids=eos_ids)
    else:
        pairs = doc_nll(model, docs, device)
    out = {
        "nll": _mean(pairs),
        "nll_tail": _mean([p for p, t in zip(pairs, tail) if t]),
        "nll_head": _mean([p for p, t in zip(pairs, tail) if not t]),
        "doc_nll": [p[0] / max(1, p[1]) for p in pairs],
        "doc_sum": [p[0] for p in pairs],
        "doc_n": [p[1] for p in pairs],
        "tail": [bool(t) for t in tail],
    }
    audit = root / "data" / lang / "heldout_units.npz"
    if audit.is_file():
        with np.load(audit) as units:
            np.testing.assert_array_equal(units["n_targets"], out["doc_n"])
            np.testing.assert_array_equal(units["tail"], tail)
            out["heldout_units"] = {k: units[k].tolist() for k in units.files}
            if "shared_tail_bytes" in units:
                common, offsets = read_docs(root / "data" / lang / "shared_tail")
                if len(offsets) != int(tail.sum()) + 1:
                    raise ValueError("shared tail windows do not match native tail membership")
                windows = [common[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
                out["shared_tail_sum"] = [s for s, _ in doc_nll(model, windows, device)]
    if position_metrics:
        out["position_metrics"] = {
            "version": 1,
            "buckets": [list(b) for b in POSITION_BUCKETS],
            "eos_token_ids": list(eos_ids),
            **{f"doc_{key}": [r[key] for r in details] for key in (
                "bucket_sum", "bucket_n", "bucket_eos_sum", "bucket_eos_n",
                "content_sum", "content_n", "eos_sum", "eos_n")},
        }
    return out


@torch.no_grad()
def belebele(model, tok, bb: dict, device: str, max_q: int = 900) -> dict:
    bos = document_start_id(tok)
    enc = lambda s: tok([s], add_special_tokens=False)["input_ids"][0]
    passages = [np.array([bos] + enc(p)[:1000], dtype=np.int64) for p in bb["passages"]]
    p_nll = _mean(doc_nll(model, passages, device))
    correct = 0
    qs = bb["questions"][:max_q]
    for q in qs:
        ctx = [bos] + enc(f"{q['passage']}\nQuestion: {q['question']}\nAnswer:")[:900]
        answers = [enc(" " + a)[:64] or [tok.eos_token_id] for a in q["answers"]]
        L = len(ctx) + max(len(a) for a in answers)
        x = torch.zeros(4, L, dtype=torch.long)
        m = torch.zeros(4, L, dtype=torch.long)
        for r, a in enumerate(answers):
            x[r, :len(ctx) + len(a)] = torch.tensor(ctx + a)
            m[r, :len(ctx) + len(a)] = 1
        x, m = x.to(device), m.to(device)
        tgt = x[:, 1:].masked_fill(m[:, 1:] == 0, -100)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            lp = -token_nll(model, hidden_states(model, x, m)[:, :-1], tgt, grad=False)
        scores = [float(lp[r, len(ctx) - 1:len(ctx) - 1 + len(a)].mean()) for r, a in enumerate(answers)]
        correct += int(np.argmax(scores)) == q["correct"]
    return {"passage_nll": p_nll, "acc": correct / max(1, len(qs)), "n_q": len(qs)}


def evaluate(model, tok, root: Path, device: str = "cuda", belebele_q: int = 300,
             *, position_metrics: bool = False) -> dict:
    """Evaluate; optional held-out diagnostics leave all legacy fields unchanged.

    EOS IDs use the complete model-config set, falling back to the tokenizer.
    Position metrics are post-hoc and are not applied to Belebele.
    """
    bb_all = json.loads((root / "data" / "belebele.json").read_text())
    out = {}
    for lang in C.LANGS:
        if position_metrics:
            configured_eos = model.config.eos_token_id
            eos_ids = _eos_ids(model, configured_eos if configured_eos is not None else tok.eos_token_id)
            r = heldout(model, root, lang, device, position_metrics=True, eos_token_id=eos_ids)
        else:
            r = heldout(model, root, lang, device)
        r["belebele"] = belebele(model, tok, bb_all[lang], device, max_q=belebele_q)
        out[lang] = r
    return out
