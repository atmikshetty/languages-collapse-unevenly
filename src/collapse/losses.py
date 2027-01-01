"""Token NLL without materialising full-vocabulary logits.

The 131k-token vocabulary makes logits for a 8 x 2048 micro batch ~8.6 GB in fp32, several
times over once softmax and gradients are counted. Here the LM head and cross-entropy run on
chunks of positions; during training each chunk is checkpointed, so only one chunk's
logits are alive at a time.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CHUNK_TOKENS = 4096


def hidden_states(model, input_ids, attention_mask=None):
    for attr in ("final_logit_softcapping", "logit_scale"):
        if getattr(model.config, attr, None) not in (None, 1.0):
            raise NotImplementedError(f"model uses {attr}; chunked loss would be wrong")
    decoder = model.get_decoder()
    return decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def _chunk_nll(head, h, t):
    return F.cross_entropy(head(h).float(), t, ignore_index=-100, reduction="none")


def token_nll(model, h: torch.Tensor, targets: torch.Tensor, grad: bool) -> torch.Tensor:
    """h: (B, T, H) hidden states that predict targets (B, T); -100 targets give 0."""
    head = model.get_output_embeddings()
    B, T, H = h.shape
    fh, ft = h.reshape(-1, H), targets.reshape(-1)
    outs = []
    for i in range(0, fh.size(0), CHUNK_TOKENS):
        hh, tt = fh[i:i + CHUNK_TOKENS], ft[i:i + CHUNK_TOKENS]
        if grad:
            outs.append(checkpoint(_chunk_nll, head, hh, tt, use_reentrant=False))
        else:
            outs.append(_chunk_nll(head, hh, tt))
    return torch.cat(outs).view(B, T)
