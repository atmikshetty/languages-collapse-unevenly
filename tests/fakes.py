"""Small offline stand-ins: a character-level tokenizer and a tiny random Llama model."""

from __future__ import annotations

import random


class CharTokenizer:
    """Maps characters to ids 3..; 0 pad, 1 BOS, 2 EOS (same specials as Apertus)."""

    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size

    def _id(self, ch: str) -> int:
        return 3 + (ord(ch) % (self.vocab_size - 3))

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[self._id(c) for c in t] for t in texts]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (int(i) - 3) % 26) for i in ids if int(i) > 2)

    def batch_decode(self, seqs, skip_special_tokens=True):
        return [self.decode(s) for s in seqs]


def fake_texts(n: int, seed: int = 0, words: int = 60) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(400)]
    weights = [1 / (i + 1) for i in range(400)]
    return [" ".join(rng.choices(vocab, weights, k=words)) for _ in range(n)]


def tiny_model(vocab_size: int = 512):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0)
    return LlamaForCausalLM(cfg)
