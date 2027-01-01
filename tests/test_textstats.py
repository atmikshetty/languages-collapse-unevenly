import math
from collections import Counter

from collapse import textstats as ts


def test_words_keeps_devanagari_marks():
    assert ts.words("नमस्ते दुनिया 2026 Hello") == ["नमस्ते", "दुनिया", "hello"]


def test_words_bengali():
    assert ts.words("আমি বাংলায় গান গাই") == ["আমি", "বাংলায়", "গান", "গাই"]


def test_tail_flags_picks_least_typical():
    freq = ts.per_million(Counter({"the": 900, "cat": 90, "zyx": 1}))
    texts = ["the the cat", "the cat", "zyx zyx", "the"] * 5
    flags = ts.tail_flags(texts, freq, frac=0.25)
    assert sum(flags) == 5
    assert all(t == "zyx zyx" for t, f in zip(texts, flags) if f)


def test_rare_vocab_and_survival():
    counts = Counter({"common": 1_000_000, "rare1": 3, "rare2": 4, "once": 1})
    rare = ts.rare_vocab(counts)
    assert rare == {"rare1", "rare2"}
    assert ts.rare_survival(Counter({"rare1": 1}), rare) == 0.5


def test_zipf_on_ideal_distribution():
    counts = Counter({f"w{r}": int(1e7 / r) for r in range(1, 2001)})
    assert abs(ts.zipf_exponent(counts) - 1.0) < 0.02


def test_distinct_and_script():
    assert ts.distinct_n(["a b a b"], 1) == 0.5
    assert ts.script_fraction("नमस्ते abc", "DEVANAGARI") > 0.5
    assert math.isnan(ts.script_fraction("123", "LATIN"))
