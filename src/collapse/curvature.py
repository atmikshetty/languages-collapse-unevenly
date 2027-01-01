"""Offline tail-loss curvature diagnostics (no training or pipeline integration).

Hessians use double backprop and Rademacher probes. Traces refer to the selected
parameter coordinates, without dimension normalization. Negative Hessian traces
are valid; the empirical Fisher is a separate, nonnegative diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .data import read_docs
from . import config as C
from .losses import hidden_states, token_nll


def probe_summary(values: Sequence[float]) -> dict:
    """Monte Carlo mean and SE across probes; one probe cannot estimate an SE."""
    n = len(values)
    if not n:
        raise ValueError("at least one probe is required")
    mean = math.fsum(values) / n
    se = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n * (n - 1))) if n > 1 else None
    return {"trace": mean, "standard_error": se, "probe_count": n,
            "probe_values": list(values)}


def hutchinson_trace(loss: torch.Tensor, parameters: Sequence[torch.Tensor], *,
                     probes: int = 16, seed: int = 0, retain_graph: bool = False) -> dict:
    """Estimate tr(d² loss / d parameters²), retaining at most one probe vector.

    ``loss`` is a scalar, usually mean token NLL. Reusing ``seed`` with the same
    ordered parameters gives identical probes for different documents, allowing
    token-weighted language probe estimates and their correlated Monte Carlo SE.
    A private device generator leaves the caller's RNG and ``.grad`` untouched.
    """
    parameters = tuple(parameters)
    if probes < 1 or not parameters or any(not p.requires_grad for p in parameters):
        raise ValueError("need positive probes and nonempty differentiable parameters")
    if loss.ndim != 0:
        raise ValueError("loss must be scalar")
    if len({p.device for p in parameters}) != 1:
        raise ValueError("selected parameters must share one device")
    if not loss.requires_grad:
        return probe_summary([0.0] * probes)
    grads = torch.autograd.grad(loss, parameters, create_graph=True, allow_unused=True)
    rng = torch.Generator(device=parameters[0].device).manual_seed(seed)
    values = []
    for i in range(probes):
        vectors = [torch.empty_like(p).bernoulli_(0.5, generator=rng).mul_(2).sub_(1)
                   for p in parameters]
        terms = [(g * v).sum() for g, v in zip(grads, vectors)
                 if g is not None and g.requires_grad]
        if terms:
            hv = torch.autograd.grad(sum(terms), parameters, allow_unused=True,
                                     retain_graph=retain_graph or i < probes - 1)
            # Float64 accumulation avoids cancellation/overflow in large sums.
            value = float(sum((h.detach() * v).sum(dtype=torch.float64)
                              for h, v in zip(hv, vectors) if h is not None))
            del hv
        else:
            value = 0.0
        values.append(value)
        # Retained dot-product graphs also reference the probe. Drop them before
        # allocating the next vector; otherwise two full probes briefly coexist.
        del terms, vectors
    return probe_summary(values)


def empirical_fisher_trace(losses: torch.Tensor, parameters: Sequence[torch.Tensor], *,
                           retain_graph: bool = False) -> dict:
    """Sum and mean of squared *individual-example* NLL gradient norms.

    Each scalar in ``losses`` defines an example: pass token NLLs for the token
    empirical Fisher, or document mean NLLs for the cheap document proxy. The
    latter includes within-document cross terms and is not an unbiased token
    Fisher estimate. This is exact on the supplied examples (no probe SE).
    """
    parameters = tuple(parameters)
    if losses.ndim != 1 or not losses.numel() or not parameters:
        raise ValueError("need a nonempty vector of losses and selected parameters")
    if any(not p.requires_grad for p in parameters):
        raise ValueError("selected parameters must require gradients")
    squares = []
    for i, loss in enumerate(losses.unbind()):
        if loss.requires_grad:
            grads = torch.autograd.grad(loss, parameters, allow_unused=True,
                                        retain_graph=retain_graph or i < len(losses) - 1)
            squares.append(float(sum(g.detach().square().sum(dtype=torch.float64)
                                     for g in grads if g is not None)))
            del grads
        else:
            squares.append(0.0)
    total = math.fsum(squares)
    return {"trace": total / len(squares), "sum_squared_gradient_norms": total,
            "example_count": len(squares), "standard_error": None, "probe_count": 0}


def select_parameters(model, *, last_k_layers: int | None = None,
                      parameter_pattern: str | None = None) -> list[tuple[str, torch.Tensor]]:
    """Select trainable coordinates: all, final decoder blocks, or a name regex.

    Final-block mode excludes embeddings, the final norm and output head. It
    measures a principal Hessian block, not an estimate of the full trace.
    """
    if last_k_layers is not None and parameter_pattern is not None:
        raise ValueError("last_k_layers and parameter_pattern are mutually exclusive")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if last_k_layers is not None:
        decoder = model.get_decoder()
        layers = getattr(decoder, "layers", getattr(decoder, "h", None))
        if layers is None or not 1 <= last_k_layers <= len(layers):
            raise ValueError("last_k_layers must select existing decoder.layers or decoder.h blocks")
        ids = {id(p) for layer in layers[-last_k_layers:] for p in layer.parameters()}
        named = [(n, p) for n, p in named if id(p) in ids]
    elif parameter_pattern is not None:
        pattern = re.compile(parameter_pattern)
        named = [(n, p) for n, p in named if pattern.search(n)]
    if not named:
        raise ValueError("parameter selection is empty")
    return named


@contextmanager
def _measurement_mode(model, parameters):
    """Freeze unused coordinates, disable dropout/cache, restore caller state."""
    ids = {id(p) for p in parameters}
    flags = [(p, p.requires_grad) for p in model.parameters()]
    training = [(m, m.training) for m in model.modules()]
    config = model.config
    cache = getattr(config, "use_cache", None)
    try:
        model.eval()
        if cache is not None:
            config.use_cache = False
        for p, enabled in flags:
            p.requires_grad_(enabled and id(p) in ids)
        # Fused SDPA kernels generally lack double backward. FlashAttention
        # models must be loaded with attn_implementation="eager" (as in the CLI).
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            yield
    finally:
        for p, enabled in flags:
            p.requires_grad_(enabled)
        for module, was_training in training:
            module.training = was_training
        if cache is not None:
            config.use_cache = cache


def document_curvature(model, docs: Sequence, *, probes: int = 16, seed: int = 0,
                       micro_batch: int = 1, fisher_mode: str = "document",
                       bf16: bool = False, last_k_layers: int | None = None,
                       parameter_pattern: str | None = None) -> dict:
    """Measure documents independently, bounding live graphs by ``micro_batch``.

    BOS is context only; every following token (including EOS) is a target,
    matching evaluate.py. Each Hessian is of that document's *mean* token NLL.
    Padding contributes neither NLL nor Fisher examples. No optimizer is used.
    Token Fisher costs one backward per target; document mode costs one per doc.
    """
    if not len(docs) or micro_batch < 1 or probes < 1:
        raise ValueError("need documents, positive micro_batch and positive probes")
    if fisher_mode not in {"none", "document", "token"}:
        raise ValueError("fisher_mode must be none, document or token")
    named = select_parameters(model, last_k_layers=last_k_layers, parameter_pattern=parameter_pattern)
    parameters = [p for _, p in named]
    device = parameters[0].device
    if any(p.device != device for p in model.parameters()):
        raise ValueError("model must reside on a single device")
    records = []
    with torch.enable_grad(), _measurement_mode(model, parameters):
        for start in range(0, len(docs), micro_batch):
            batch = docs[start:start + micro_batch]
            lengths = [len(doc) for doc in batch]
            if min(lengths) < 2:
                raise ValueError("every document needs context and at least one target")
            x = torch.zeros(len(batch), max(lengths), dtype=torch.long, device=device)
            mask = torch.zeros_like(x)
            for row, doc in enumerate(batch):
                x[row, :len(doc)] = torch.tensor(doc, dtype=torch.long, device=device)
                mask[row, :len(doc)] = 1
            targets = x[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                hidden = hidden_states(model, x, mask)
                nll = token_nll(model, hidden[:, :-1], targets, grad=True)
            for row, length in enumerate(lengths):
                losses = nll[row, :length - 1]
                mean = losses.mean()
                more = row < len(batch) - 1
                hessian = hutchinson_trace(mean, parameters, probes=probes, seed=seed,
                                           retain_graph=more or fisher_mode != "none")
                fisher = None
                if fisher_mode != "none":
                    examples = losses if fisher_mode == "token" else mean.reshape(1)
                    fisher = empirical_fisher_trace(examples, parameters, retain_graph=more)
                    fisher["example_unit"] = "token" if fisher_mode == "token" else "document_mean_nll"
                records.append({"doc_index": start + row, "target_count": length - 1,
                                "nll": float(mean.detach()), "hessian": hessian, "fisher": fisher})
            del hidden, nll, losses, mean
    return {"documents": records, "parameter_names": [name for name, _ in named],
            "parameter_count": sum(p.numel() for p in parameters), "seed": seed,
            "micro_batch": micro_batch, "bf16_autocast": bf16, "fisher_mode": fisher_mode}


def aggregate_documents(records: Sequence[dict]) -> dict:
    """Token-weighted Hessian of the corpus mean; Fisher uses its example unit.

    Document probe vectors MUST come from the same ordered parameters and seed.
    SE is computed after aggregating each shared probe, never by pretending that
    document errors are independent. It is conditional on the chosen documents.
    """
    if not records:
        raise ValueError("cannot aggregate an empty set")
    tokens = sum(r["target_count"] for r in records)
    probes = records[0]["hessian"]["probe_count"]
    if tokens < 1 or any(r["hessian"]["probe_count"] != probes for r in records):
        raise ValueError("need targets and consistent probe counts")
    values = [math.fsum(r["target_count"] * r["hessian"]["probe_values"][i] for r in records) / tokens
              for i in range(probes)]
    fisher = None
    if any(r["fisher"] is not None for r in records):
        if any(r["fisher"] is None for r in records):
            raise ValueError("cannot mix missing and measured Fisher traces")
        units = {r["fisher"]["example_unit"] for r in records}
        if len(units) != 1:
            raise ValueError("cannot mix token and document Fisher traces")
        count = sum(r["fisher"]["example_count"] for r in records)
        total = math.fsum(r["fisher"]["sum_squared_gradient_norms"] for r in records)
        fisher = {"trace": total / count, "sum_squared_gradient_norms": total,
                  "example_count": count, "example_unit": units.pop(),
                  "standard_error": None, "probe_count": 0}
    return {"document_count": len(records), "target_count": tokens,
            "nll": math.fsum(r["target_count"] * r["nll"] for r in records) / tokens,
            "hessian": probe_summary(values), "fisher": fisher}


def heldout_curvature(model, root: Path, lang: str, *, scope: str = "tail",
                      max_docs: int | None = 100, seed: int = 0, **options) -> dict:
    """Read evaluate.py's memmapped heldout layout; retain original document IDs.

    If capped by max_docs, sample without replacement with a private seeded RNG
    and restore file order. The language summary covers only sampled documents.
    """
    if scope not in {"tail", "head", "all"} or (max_docs is not None and max_docs < 1):
        raise ValueError("need tail/head/all scope and a positive max_docs (or None)")
    path = Path(root) / "data" / lang
    flat, offsets = read_docs(path / "heldout")
    tail = np.load(path / "heldout_tail.npy", allow_pickle=False)
    count = len(offsets) - 1
    if (tail.shape != (count,) or not np.isin(tail, [0, 1]).all()
            or offsets[0] != 0 or offsets[-1] != len(flat) or np.any(np.diff(offsets) < 2)):
        raise ValueError(f"{lang}: inconsistent heldout offsets or tail flags")
    tail = tail.astype(bool)
    indices = np.flatnonzero(tail if scope == "tail" else ~tail if scope == "head" else np.ones(count, bool))
    if not len(indices):
        raise ValueError(f"{lang}: no documents in {scope} scope")
    available = len(indices)
    if max_docs is not None and len(indices) > max_docs:
        indices = np.sort(np.random.default_rng(seed).choice(indices, size=max_docs, replace=False))
    docs = [flat[offsets[i]:offsets[i + 1]] for i in indices]
    result = document_curvature(model, docs, seed=seed, **options)
    for index, record in zip(indices, result["documents"]):
        record["doc_index"] = int(index)
        record["tail"] = bool(tail[index])
    result["summary"] = aggregate_documents(result["documents"])
    result["selection"] = {"scope": scope, "available_documents": available,
                           "selected_documents": len(indices), "max_docs": max_docs,
                           "sampling": "uniform_without_replacement_seeded_then_sorted"}
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Local-checkpoint CLI; CPU by default, never downloads weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local Hugging Face checkpoint directory")
    parser.add_argument("--root", type=Path, required=True, help="contains data/<lang>/heldout*")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file (must not exist)")
    parser.add_argument("--langs", nargs="+", choices=C.LANGS, default=list(C.LANGS))
    parser.add_argument("--scope", choices=("tail", "head", "all"), default="tail")
    parser.add_argument("--max-docs", type=int, default=100, help="per language; 0 selects all in scope")
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fisher", choices=("none", "document", "token"), default="document",
                        help="token is exact but costs one backward per target; document is a proxy")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bf16", action="store_true", help="optional bf16 autocast; master weights stay fp32")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--last-k-layers", type=int, help="only final k decoder blocks, excluding the head")
    subset.add_argument("--parameter-pattern", help="regex matching parameter names")
    args = parser.parse_args(argv)
    if not args.checkpoint.is_dir():
        parser.error("checkpoint must be an existing local directory")
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    if args.max_docs < 0 or args.probes < 1 or args.micro_batch < 1:
        parser.error("max-docs must be >= 0; probes and micro-batch must be positive")
    if args.last_k_layers is not None and args.last_k_layers < 1:
        parser.error("last-k-layers must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    for lang in args.langs:
        for filename in ("heldout.bin", "heldout_offsets.npy", "heldout_tail.npy"):
            if not (args.root / "data" / lang / filename).is_file():
                parser.error(f"missing data file: {args.root / 'data' / lang / filename}")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(args.checkpoint), local_files_only=True, dtype=torch.float32,
        attn_implementation="eager").to(args.device)
    result = {"schema_version": 1, "checkpoint": str(args.checkpoint.resolve()),
              "root": str(args.root.resolve()), "device": args.device,
              "objective": "sum of target NLL / target count (nats/token, includes EOS; excludes BOS/pad)",
              "hessian_method": "Rademacher double-backprop; shared probes across documents",
              "standard_error_scope": "Monte Carlo probes only, conditional on selected documents",
              "fisher_note": "document mode is squared mean-NLL gradients, not token Fisher",
              "parameter_subset": {"last_k_layers": args.last_k_layers,
                                   "parameter_pattern": args.parameter_pattern},
              "languages": {}}
    for lang in dict.fromkeys(args.langs):
        result["languages"][lang] = heldout_curvature(
            model, args.root, lang, scope=args.scope, max_docs=args.max_docs or None,
            seed=args.seed, probes=args.probes, micro_batch=args.micro_batch,
            fisher_mode=args.fisher, bf16=args.bf16, last_k_layers=args.last_k_layers,
            parameter_pattern=args.parameter_pattern)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing reports even if another process races.
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
