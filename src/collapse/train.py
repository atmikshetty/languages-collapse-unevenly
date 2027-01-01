"""Continued pretraining on one generation's documents.

fp32 master weights with bf16 autocast (pure-bf16 AdamW drops updates at lr ~2e-5).
Documents are shuffled and packed into seq_len rows; labels are -100 before each doc's
loss_start, so prefixes never become targets.
"""

from __future__ import annotations

import gc
import math
import time

import numpy as np
import torch

from .config import TrainCfg
from .losses import hidden_states, token_nll
from .mix import Doc


def pack(docs: list[Doc], seq_len: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    order = rng.permutation(len(docs))
    toks = np.concatenate([docs[i][0] for i in order]).astype(np.int64)
    mask = np.concatenate([np.arange(len(docs[i][0])) >= docs[i][1] for i in order])
    n = len(toks) // seq_len
    if n == 0:
        raise ValueError("not enough tokens for one packed row")
    toks = toks[: n * seq_len].reshape(n, seq_len)
    mask = mask[: n * seq_len].reshape(n, seq_len)
    labels = np.where(mask, toks, -100)
    return torch.from_numpy(toks), torch.from_numpy(labels)


def lr_at(step: int, total: int, cfg: TrainCfg) -> float:
    warm = max(1, int(cfg.warmup_frac * total))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))


def train(model, docs: list[Doc], cfg: TrainCfg, seed: int, device: str = "cuda", log=print) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    seq_len = min(cfg.seq_len, getattr(model.config, "max_position_embeddings", cfg.seq_len))
    inputs, labels = pack(docs, seq_len, rng)
    rows_per_step = max(1, cfg.global_batch_tokens // seq_len)
    steps = max(1, len(inputs) // rows_per_step)
    model.to(device).train()
    if cfg.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8, fused=device == "cuda",
    )
    use_amp = device == "cuda"
    micro = min(cfg.micro_batch, rows_per_step)
    fwd = (lambda x: hidden_states(model, x))
    if cfg.compile:
        fwd = torch.compile(fwd)
    t0, losses, tokens = time.time(), [], 0
    step = 0
    while step < steps:
        rows = slice(step * rows_per_step, (step + 1) * rows_per_step)
        x_all, y_all = inputs[rows], labels[rows]
        n_targets = int((y_all[:, 1:] != -100).sum())
        oom = False
        try:
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for i in range(0, len(x_all), micro):
                x = x_all[i:i + micro].to(device, non_blocking=True)
                y = y_all[i:i + micro].to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    h = fwd(x)
                    loss = token_nll(model, h[:, :-1], y[:, 1:], grad=True).sum() / max(1, n_targets)
                loss.backward()
                loss_sum += float(loss.detach())
                del h, loss
        except torch.OutOfMemoryError:
            oom = True
        if oom:  # outside the except block, so the traceback no longer pins activations
            h = loss = None
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            if micro == 1:
                raise torch.OutOfMemoryError("OOM at micro batch 1")
            micro //= 2
            log(f"OOM, micro batch -> {micro}")
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, steps, cfg)
        opt.step()
        losses.append(loss_sum)
        tokens += x_all.numel()
        if step % 20 == 0 or step == steps - 1:
            el = time.time() - t0
            log(f"step {step + 1}/{steps} loss {loss_sum:.4f} tok/s {tokens / max(el, 1e-6):,.0f}")
        step += 1
    model.eval()
    del opt
    return {
        "steps": steps, "rows": int(len(inputs)), "seq_len": seq_len, "micro_batch": micro,
        "train_tokens": int(tokens), "first_loss": losses[0], "final_loss": float(np.mean(losses[-5:])),
        "loss_curve": [float(x) for x in losses], "lr_curve": [lr_at(i, steps, cfg) for i in range(steps)],
        "tok_per_s": tokens / max(time.time() - t0, 1e-6),
        "seconds": time.time() - t0,
    }
