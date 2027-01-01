"""Word-level statistics used to define the tail and to measure its erosion.

Pre-registered definitions (do not change after the pilot without a note in docs/):
- word: a maximal run of Unicode letters, marks or digits (``\\w`` plus combining marks),
  lowercased. Devanagari and Bengali vowel signs are marks, so they stay inside words.
- frequency table: word counts over the language's real training pool.
- rare word: real frequency below 5 per million words and seen at least 3 times.
- document typicality: mean log10 frequency-per-million of its words (unseen words
  count as 0.01 per million). The tail slice is the bottom 10% of held-out documents.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Iterable

WORD_RE = re.compile(r"[\wऀ-ॿঀ-৿]+", re.UNICODE)
UNSEEN_PER_MILLION = 0.01
RARE_PER_MILLION = 5.0
RARE_MIN_COUNT = 3


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text) if not w.isdigit()]


def count_words(texts: Iterable[str]) -> Counter:
    c: Counter = Counter()
    for t in texts:
        c.update(words(t))
    return c


def per_million(counts: Counter) -> dict[str, float]:
    total = sum(counts.values()) or 1
    return {w: n * 1e6 / total for w, n in counts.items()}


def typicality(text: str, freq_pm: dict[str, float]) -> float:
    ws = words(text)
    if not ws:
        return math.log10(UNSEEN_PER_MILLION)
    return sum(math.log10(freq_pm.get(w, UNSEEN_PER_MILLION)) for w in ws) / len(ws)


def tail_flags(texts: list[str], freq_pm: dict[str, float], frac: float = 0.10) -> list[bool]:
    scores = [typicality(t, freq_pm) for t in texts]
    k = max(1, int(round(frac * len(texts))))
    cut = sorted(scores)[k - 1]
    flags, taken = [], 0
    for s in scores:
        hit = s <= cut and taken < k
        taken += hit
        flags.append(hit)
    return flags


def rare_vocab(counts: Counter) -> set[str]:
    pm = per_million(counts)
    return {w for w, n in counts.items() if n >= RARE_MIN_COUNT and pm[w] < RARE_PER_MILLION}


def rare_survival(sample_counts: Counter, rare: set[str]) -> float:
    """Fraction of the real rare vocabulary that appears at least once in a sample."""
    if not rare:
        return float("nan")
    return sum(1 for w in rare if sample_counts.get(w, 0) > 0) / len(rare)


def distinct_n(texts: Iterable[str], n: int) -> float:
    total, uniq = 0, set()
    for t in texts:
        ws = words(t)
        grams = [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / total if total else float("nan")


def zipf_exponent(counts: Counter, lo: int = 10, hi: int = 1000) -> float:
    """Least-squares slope of log frequency vs log rank over ranks [lo, hi]."""
    freqs = sorted(counts.values(), reverse=True)[lo - 1:hi]
    if len(freqs) < 10:
        return float("nan")
    xs = [math.log(lo + i) for i in range(len(freqs))]
    ys = [math.log(f) for f in freqs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return -num / den


SCRIPTS = {"en": "LATIN", "hi": "DEVANAGARI", "bn": "BENGALI", "sw": "LATIN", "hi_latn": "LATIN"}


def script_fraction(text: str, script: str) -> float:
    """Share of letters in the given Unicode script (e.g. 'DEVANAGARI')."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return float("nan")
    hit = sum(1 for ch in letters if unicodedata.name(ch, "").startswith(script))
    return hit / len(letters)


def corpus_stats(texts: list[str], lang: str, rare: set[str], control_counts: Counter | None) -> dict:
    """Stats for one language's synthetic (or control) corpus."""
    counts = count_words(texts)
    out = {
        "n_docs": len(texts),
        "n_words": sum(counts.values()),
        "types": len(counts),
        "distinct_1": distinct_n(texts, 1),
        "distinct_2": distinct_n(texts, 2),
        "distinct_3": distinct_n(texts, 3),
        "zipf": zipf_exponent(counts),
        "rare_survival": rare_survival(counts, rare),
        "script_fraction": (
            sum(script_fraction(t, SCRIPTS[lang]) for t in texts[:2000]) / max(1, min(len(texts), 2000))
        ),
    }
    if control_counts is not None:
        out["rare_survival_control"] = rare_survival(control_counts, rare)
    return out
