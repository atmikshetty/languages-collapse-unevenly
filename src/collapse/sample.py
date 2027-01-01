"""Synthetic data generation: prefix-conditioned, temperature 1.0, no truncation.

Each request gets its own seed derived from (run seed, generation, language, index):
a single fixed seed shared across generations can itself cause diversity collapse
(2609.11149). Run as a subprocess on GPU so vLLM gets a clean CUDA context:
    python -m collapse.sample --ckpt DIR --root ROOT --out GEN_DIR --budgets JSON --seed S --gen G
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .config import SampleCfg
from .mix import Doc, loss_tokens, save_synth, synth_path, take_budget


def request_seed(seed: int, gen: int, lang: str, i: int) -> int:
    h = hashlib.sha256(f"{seed}/{gen}/{lang}/{i}".encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def pick_prefixes(root: Path, lang: str, n: int, seed: int, gen: int) -> np.ndarray:
    pre = np.load(root / "data" / lang / "prefix.npy")
    rng = np.random.default_rng(request_seed(seed, gen, lang, -1))
    return pre[rng.integers(0, len(pre), size=n)]


def stop_ids(eos) -> tuple[int, ...]:
    """Normalize a complete stop set; the legacy off path still uses one EOS."""
    ids = (eos,) if isinstance(eos, int) else tuple(eos)
    if not ids or any(not isinstance(i, int) or i < 0 for i in ids):
        raise ValueError("a nonempty set of nonnegative stop token IDs is required")
    return tuple(dict.fromkeys(ids))


def draw_stopping(content, probabilities, eos, seed):
    """Draw the first hazard event, replacing that step's proposed content token.

    probabilities[t, j] is the *unconditional* hazard-model probability of stop
    ID j before content[t]. There are exactly K decisions for a K-token cap;
    surviving all K returns K content tokens without an invented stop label.
    Separate RNG streams keep these draws independent of the content proposal.
    """
    ids = stop_ids(eos)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (len(content), len(ids)):
        raise ValueError("stop probability shape does not match content/stop IDs")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs.sum(axis=1) > 1 + 1e-6).any():
        raise ValueError("invalid stop probabilities")
    if any(t in ids for t in content):
        raise ValueError("content proposal contains a banned stop ID")
    rng = np.random.default_rng(request_seed(seed, 0, "hazard", 0))
    for t, row in enumerate(probs):
        # One uniform selects stop ID j with probability p_j and continuation
        # with the remaining mass. No hazard division (including at h=0 or 1).
        j = int(np.searchsorted(np.cumsum(row), rng.random(), side="right"))
        if j < len(ids):
            return list(content[:t]) + [ids[j]]
    return list(content)


def hf_stop_probs(model, prompts, contents, eos, batch_size=8, chunk_tokens=128):
    """One causal decoder prefill per proposal, with bounded LM-head chunks.

    Score position len(prefix)-1+t, i.e. *before* proposed token t. Padding is
    masked and no proposal suffix can affect an earlier hazard. Uses the same
    decoder/head contract as losses.py, so unsupported logit transforms fail.
    Returns only stop probabilities, never a full sequence-by-vocabulary tensor.
    """
    import torch

    from .losses import hidden_states

    ids = stop_ids(eos)
    if len(prompts) != len(contents) or any(not p or not c for p, c in zip(prompts, contents)):
        raise ValueError("need matching nonempty prefixes and content proposals")
    if batch_size < 1 or chunk_tokens < 1:
        raise ValueError("scoring batch/chunk sizes must be positive")
    device = next(model.parameters()).device
    result = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            ps, cs = prompts[start:start + batch_size], contents[start:start + batch_size]
            lengths = [len(p) + len(c) for p, c in zip(ps, cs)]
            x = torch.zeros((len(ps), max(lengths)), dtype=torch.long, device=device)
            mask = torch.zeros_like(x)
            for i, (p, c) in enumerate(zip(ps, cs)):
                x[i, :lengths[i]] = torch.tensor(list(p) + list(c), device=device)
                mask[i, :lengths[i]] = 1
            h = hidden_states(model, x, attention_mask=mask)
            head = model.get_output_embeddings()
            for i, (p, c) in enumerate(zip(ps, cs)):
                hh = h[i, len(p) - 1:len(p) - 1 + len(c)]
                rows = []
                for j in range(0, len(c), chunk_tokens):
                    logits = head(hh[j:j + chunk_tokens]).float()
                    rows.append((logits[:, ids] - logits.logsumexp(-1, keepdim=True)).exp().cpu().numpy())
                result.append(np.concatenate(rows))
    return result


def hf_anchored_generate(model, anchor_model, cfg: SampleCfg, eos):
    """CPU reference q(0,g) / q(g,0), exact for raw model logits at T=1.

    This intentionally ignores HF generation_config processors: the intervention
    is defined on model probabilities, with only the common finite token cap.
    Identical models recover ordinary raw-logit ancestral sampling in law, not
    the same random draws. Models must be in eval mode with the same token IDs.
    """
    import torch

    if cfg.stopping_mode == "off":
        raise ValueError("select q0g or qg0 for anchored generation")
    content_model, hazard_model = ((model, anchor_model) if cfg.stopping_mode == "q0g"
                                   else (anchor_model, model))
    if content_model.training or hazard_model.training:
        raise ValueError("anchored models must be in eval mode")
    ids = stop_ids(eos)
    if content_model.config.vocab_size != hazard_model.config.vocab_size:
        raise ValueError("anchor and current models must share the vocabulary")
    device = next(content_model.parameters()).device

    def gen(prompts, seeds):
        if len(prompts) != len(seeds):
            raise ValueError("one seed per prefix is required")
        proposals = []
        with torch.inference_mode():
            for p, s in zip(prompts, seeds):
                rng = torch.Generator(device=device).manual_seed(request_seed(s, 0, "content", 0))
                x = torch.tensor([p], dtype=torch.long, device=device)
                content = []
                for _ in range(cfg.max_new_tokens):
                    logits = content_model(x).logits[:, -1].float().clone()
                    logits[:, ids] = -torch.inf
                    if not torch.isfinite(logits).any():
                        raise ValueError("content model has no non-stop probability mass")
                    token = torch.multinomial(logits.softmax(-1), 1, generator=rng)
                    content.append(int(token.item()))
                    x = torch.cat((x, token), dim=1)
                proposals.append(content)
        probs = hf_stop_probs(hazard_model, prompts, proposals, ids)
        return [draw_stopping(c, h, ids, s) for c, h, s in zip(proposals, probs, seeds)]

    return gen


def vllm_generate(ckpt: str, cfg: SampleCfg, engine_seed: int = 0, fixed_util: bool = False,
                  ban_stop_ids=None):
    """One engine seed per (run seed, generation). Per-request seeds made vLLM 0.31 launch one
    exponential_ kernel per seeded request per decode step (topk_topp_sampler.py), which
    capped throughput at ~50k tok/s; a seed that changes every generation still avoids the
    fixed-seed-across-generations pitfall."""
    if cfg.stopping_mode != "off" and ban_stop_ids is None:
        raise ValueError("use anchored_vllm_generate for an anchored configuration")
    from vllm import LLM, SamplingParams

    import torch

    # The parent process may still hold some GPU memory after training; vLLM refuses to start if
    # the requested fraction exceeds what is free, so ask only for what is actually available.
    free, total = torch.cuda.mem_get_info()
    util = cfg.gpu_memory_utilization if fixed_util else min(cfg.gpu_memory_utilization, free / total - 0.04)
    if util < 0.3 and not fixed_util:
        raise RuntimeError(f"only {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB; refusing to sample")
    print(f"[sample] vLLM gpu_memory_utilization {util:.2f} (free {free / 2**30:.1f} GiB)", flush=True)
    # Qwen checkpoints can ship generation defaults; the experiment controls sampling.
    config_file = Path(ckpt) / "config.json"
    is_qwen = config_file.is_file() and json.loads(config_file.read_text()).get("model_type") == "qwen2"
    engine_extra = {"generation_config": "vllm"} if ban_stop_ids is not None or is_qwen else {}
    llm = LLM(model=ckpt, dtype="bfloat16", gpu_memory_utilization=util,
              max_model_len=cfg.prefix_tokens + 1 + cfg.max_new_tokens + 8, enable_prefix_caching=False,
              max_num_seqs=cfg.max_num_seqs, max_num_batched_tokens=cfg.max_num_batched_tokens,
              seed=engine_seed, **engine_extra)

    observed = {"stop": 0, "length": 0}

    def gen(prompts: list[list[int]], seeds: list[int]) -> list[list[int]]:
        extra = {}
        if ban_stop_ids is not None:
            # Direct SamplingParams constructor preserves -inf in vLLM 0.31.
            # from_optional() / OpenAI APIs clamp to -100 and are NOT equivalent.
            extra = {"logit_bias": {i: -float("inf") for i in stop_ids(ban_stop_ids)},
                     "ignore_eos": True}
        params = SamplingParams(temperature=cfg.temperature, top_p=cfg.top_p, top_k=-1,
                                max_tokens=cfg.max_new_tokens, skip_special_tokens=False,
                                detokenize=False, **extra)  # we only use token ids
        if ban_stop_ids is not None and any(params.logit_bias[i] != -float("inf") for i in ban_stop_ids):
            raise RuntimeError("vLLM did not preserve the exact stop ban")
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        if is_qwen and ban_stop_ids is None:
            eos = json.loads(config_file.read_text())["eos_token_id"]
            for request in outs:
                out = request.outputs[0]
                ids = list(out.token_ids)
                if out.finish_reason == "stop" and ids and ids[-1] == eos and eos not in ids[:-1]:
                    observed["stop"] += 1
                elif out.finish_reason == "length" and len(ids) == cfg.max_new_tokens and eos not in ids:
                    observed["length"] += 1
                else:
                    raise ValueError("vLLM finish reason inconsistent with returned Qwen token IDs")
        return [list(o.outputs[0].token_ids) for o in outs]

    gen.finish_counts = observed
    return gen


def anchored_vllm_generate(ckpt: str, anchor_ckpt: str, cfg: SampleCfg, engine_seed: int, eos,
                           load_hazard=None):
    """Stock vLLM stop-banned proposals plus an HF causal hazard prefill.

    Exact finite-cap factorization for the distributions returned by the two
    backends. Relative to a common ideal fp32 model, bf16 vLLM content and HF
    fp32 hazards introduce backend/precision error (not a stop-time heuristic).
    Both checkpoints must use the same vocabulary/tokenizer. No survival cutoff
    or rejection of capped proposals is used. One engine reserves room for the
    scorer; proposal chunks bound CPU storage, decoder batches bound GPU memory.
    """
    if cfg.stopping_mode == "off":
        raise ValueError("select q0g or qg0 for anchored generation")
    content_ckpt, hazard_ckpt = ((ckpt, anchor_ckpt) if cfg.stopping_mode == "q0g"
                                 else (anchor_ckpt, ckpt))
    ids = stop_ids(eos)
    if load_hazard is None:
        import torch
        from transformers import AutoModelForCausalLM

        def load_hazard(path):
            return AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.float32, attn_implementation="sdpa").to("cuda").eval()

    hazard_model = load_hazard(hazard_ckpt)
    content_gen = vllm_generate(content_ckpt, cfg, engine_seed, ban_stop_ids=ids)

    def gen(prompts, seeds):
        if len(prompts) != len(seeds):
            raise ValueError("one seed per prefix is required")
        result = []
        for start in range(0, len(prompts), 256):
            ps, ss = prompts[start:start + 256], seeds[start:start + 256]
            cs = content_gen(ps, ss)
            if len(cs) != len(ps) or any(len(c) != cfg.max_new_tokens for c in cs):
                raise RuntimeError("stop-banned vLLM must return one full-cap proposal per request")
            hs = hf_stop_probs(hazard_model, ps, cs, ids)
            result.extend(draw_stopping(c, h, ids, s) for c, h, s in zip(cs, hs, ss))
        return result

    return gen


def _engine_worker(ckpt: str, cfg_dict: dict, seed: int, util: float, in_q, out_q) -> None:
    """One vLLM engine in its own process; serves prompt lists until it gets None."""
    import dataclasses

    cfg = dataclasses.replace(SampleCfg(**cfg_dict), gpu_memory_utilization=util)
    gen = vllm_generate(ckpt, cfg, seed, fixed_util=True)
    out_q.put("ready")
    while True:
        job = in_q.get()
        if job is None:
            break
        out_q.put(gen(job, []))


def multi_vllm_generate(ckpt: str, cfg: SampleCfg, engine_seed: int, k: int):
    """k engines on one GPU. Small models leave vLLM CPU-bound (GPU 16-34% busy while sampling),
    so independent engines fed disjoint prompt shards raise throughput."""
    if cfg.stopping_mode != "off":
        raise ValueError("use anchored_vllm_generate for an anchored configuration")
    import dataclasses
    import multiprocessing as mp

    import torch

    if k <= 1:
        return vllm_generate(ckpt, cfg, engine_seed), lambda: None
    free, total = torch.cuda.mem_get_info()
    util = (min(cfg.gpu_memory_utilization, free / total - 0.04)) / k
    ctx = mp.get_context("spawn")
    workers = []

    def wait(p, out_q):
        """Next message from a worker; raise instead of hanging if the worker dies."""
        import queue

        while True:
            try:
                return out_q.get(timeout=5)
            except queue.Empty:
                if not p.is_alive():
                    raise RuntimeError(f"vLLM engine worker exited with code {p.exitcode}")

    # Start engines one at a time: concurrent startups see each other's allocations during
    # vLLM's memory profiling and can conclude there is no room for the KV cache.
    for i in range(k):
        in_q, out_q = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=_engine_worker, args=(ckpt, dataclasses.asdict(cfg), engine_seed + i, util, in_q, out_q))
        p.start()
        workers.append((p, in_q, out_q))
        if wait(p, out_q) != "ready":
            raise RuntimeError("engine failed to start")
    print(f"[sample] {k} vLLM engines up, {util:.2f} of GPU memory each", flush=True)

    def gen(prompts, seeds):
        shards = [prompts[i::k] for i in range(k)]
        for (_, in_q, _), sh in zip(workers, shards):
            in_q.put(sh)
        outs = [wait(p, out_q) for p, _, out_q in workers]
        merged = [None] * len(prompts)
        for i, o in enumerate(outs):
            merged[i::k] = o
        return merged

    def close():
        for p, in_q, _ in workers:
            in_q.put(None)
        for p, _, _ in workers:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()

    return gen, close


def hf_generate(model, cfg: SampleCfg, eos: int, anchor_model=None):
    """Slow reference sampler for CPU tests."""
    if cfg.stopping_mode != "off":
        if anchor_model is None:
            raise ValueError("anchored sampling needs the gen-0 anchor model")
        return hf_anchored_generate(model, anchor_model, cfg, eos)
    import torch

    def gen(prompts, seeds):
        res = []
        for p, s in zip(prompts, seeds):
            torch.manual_seed(s)
            out = model.generate(torch.tensor([p]), do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p,
                                 top_k=0, max_new_tokens=cfg.max_new_tokens, eos_token_id=eos, pad_token_id=eos)
            res.append(out[0, len(p):].tolist())
        return res

    return gen


def produce(gen_fn, root: Path, out_dir: Path, budgets: dict[str, int], seed: int, gen: int,
            cfg: SampleCfg, eos: int, log=print) -> dict:
    """Generate to exact loss-token budgets, recording generation-cap censoring.

    By default, close capped continuations with EOS for historical reproducibility.
    With close_capped=False, keep them open: train.pack concatenates documents and
    masks each synthetic document's first loss_start tokens (BOS plus prefix), so
    the next synthetic document's BOS/prefix is never a target and supplies no
    stop label. Real documents retain their existing loss_start=0/BOS labels in
    mixed arms. Cross-document attention is unchanged. mix.loss_tokens and
    mix.take_budget count len(tokens) - loss_start without assuming EOS, so need
    no changes.
    chain.synth_stats skips special tokens when decoding, so omitting an appended
    EOS leaves that continuation's text unchanged; budget-selected corpora can differ.

    The generator returns EOS-terminated or cap-exhausted continuations. capped
    records the latter before take_budget trims the final retained document; a
    budget trim can independently remove EOS and is not generation-cap censoring.
    """
    # The opt-in mode uses the full stop set. Keep the off branch's operations
    # and scalar-EOS convention unchanged, including its golden request trace.
    stops = stop_ids(eos) if cfg.stopping_mode != "off" else (eos,)
    stats = {}
    for lang, budget in budgets.items():
        t0 = time.time()
        docs: list[Doc] = []
        capped: list[bool] = []
        n_req, est_len, rounds = 0, cfg.max_new_tokens * 0.9, 0
        while loss_tokens(docs) < budget:
            need = budget - loss_tokens(docs)
            n = int(need / max(est_len, 8) * 1.03) + 16
            prompts = pick_prefixes(root, lang, n, seed, gen * 1000 + rounds)
            seeds = [request_seed(seed, gen, lang, n_req + i) for i in range(n)]
            outs = gen_fn([p.tolist() for p in prompts], seeds)
            for p, o in zip(prompts, outs):
                stop_at = next((i for i, token in enumerate(o) if token in stops), None)
                hit_cap = stop_at is None
                if hit_cap:
                    if cfg.close_capped:
                        o = o + [eos]  # historical false stop label at max_new_tokens
                else:
                    o = o[:stop_at + 1]
                docs.append((np.array(list(p) + o, dtype=np.uint32), len(p)))
                capped.append(hit_cap)
            n_req += n
            rounds += 1
            est_len = loss_tokens(docs) / max(1, len(docs))
        docs = take_budget(docs, budget)
        capped = capped[:len(docs)]
        save_synth(synth_path(out_dir, lang), docs, capped=capped)
        el = time.time() - t0
        stats[lang] = {"docs": len(docs), "loss_tokens": loss_tokens(docs), "requests": n_req,
                       "mean_len": loss_tokens(docs) / max(1, len(docs)), "seconds": el,
                       "tok_per_s": loss_tokens(docs) / max(el, 1e-6), "rounds": rounds,
                       "capped_docs": sum(capped), "capped_fraction": sum(capped) / max(1, len(docs))}
        if cfg.stopping_mode != "off":
            stats[lang]["stopping_mode"] = cfg.stopping_mode
            stats[lang]["stop_ids"] = list(stops)
            stats[lang]["cap_policy"] = "right_censored_open"
        log(f"[sample {lang}] {stats[lang]}")
    return stats


def resolve_anchor_ckpt(ckpt: str, out_dir: Path, seed: int, explicit: str = "") -> str:
    """Find gen 0 in this new run; ambiguity fails rather than choosing a teacher.

    Explicit paths support standalone use. Automatic inference is restricted to
    chain.py's layout, with a unique shares/seed anchor. Never falls back to the
    original pretrained base, which is not the trained generation-zero model.
    """
    if explicit:
        return explicit
    if out_dir.name.startswith("gen0-"):
        return ckpt
    candidates = sorted(out_dir.parent.parent.glob(f"gen0-*-s{seed}/ckpt"))
    if len(candidates) != 1:
        raise ValueError(f"expected one gen-0 anchor for seed {seed}, found {len(candidates)}; set anchor_ckpt")
    return str(candidates[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budgets", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--cfg", default="{}")
    a = ap.parse_args()
    cfg = SampleCfg(**json.loads(a.cfg))
    from transformers import AutoConfig

    model_cfg = AutoConfig.from_pretrained(a.ckpt)
    eos = model_cfg.eos_token_id
    anchor = ""
    if cfg.stopping_mode == "off":
        eos = eos[0] if isinstance(eos, list) else eos
    else:
        from transformers import GenerationConfig

        anchor = resolve_anchor_ckpt(a.ckpt, Path(a.out), a.seed, cfg.anchor_ckpt)
        anchor_cfg = AutoConfig.from_pretrained(anchor)
        if anchor_cfg.vocab_size != model_cfg.vocab_size:
            raise ValueError("anchor/current vocabularies differ")
        # vLLM also honors generation_config EOS IDs; ban and score their union.
        # Compare both checkpoints' complete sets so swapping cannot change stops.
        def checkpoint_stops(path, config):
            ids = set(stop_ids(config.eos_token_id))
            if (Path(path) / "generation_config.json").exists():
                extra = GenerationConfig.from_pretrained(path).eos_token_id
                if extra is not None:
                    ids.update(stop_ids(extra))
            return ids

        current_ids = checkpoint_stops(a.ckpt, model_cfg)
        if current_ids != checkpoint_stops(anchor, anchor_cfg):
            raise ValueError("anchor/current stop ID sets differ")
        eos = tuple(sorted(current_ids))
    engine_seed = request_seed(a.seed, a.gen, "engine", 0)
    if cfg.stopping_mode == "off":
        gen, close = multi_vllm_generate(a.ckpt, cfg, engine_seed, cfg.engines)
    else:
        gen = anchored_vllm_generate(a.ckpt, anchor, cfg, engine_seed, eos)
        close = lambda: None  # subprocess exit releases the engine and scorer
    try:
        stats = produce(gen, Path(a.root), Path(a.out), json.loads(a.budgets), a.seed, a.gen, cfg, eos)
    finally:
        close()
    if model_cfg.model_type == "qwen2" and a.gen == 0:
        counts = gen.finish_counts
        if not all(counts.values()):
            raise ValueError("Qwen gen0 requires observed EOS and full-cap requests")
        (Path(a.out) / "vllm_finish.json").write_text(json.dumps(counts))
    (Path(a.out) / "sample_stats.json").write_text(json.dumps(stats, indent=2))
    if cfg.stopping_mode != "off":
        from dataclasses import asdict

        (Path(a.out) / "sampler_manifest.json").write_text(json.dumps({
            "sample_cfg": asdict(cfg), "current_ckpt": a.ckpt, "anchor_ckpt": anchor,
            "engine_seed": engine_seed, "stop_ids": list(eos),
            "content_backend": "vllm_bfloat16", "hazard_backend": "hf_float32",
            "cap_policy": "right_censored_open", "version": 1,
        }, indent=2))


if __name__ == "__main__":
    main()
