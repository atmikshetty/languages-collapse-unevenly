"""Experiment configuration: languages, data sources, arms and phases.

Everything that changes a result lives here, so a run is fully described by
(phase, model, arm, seed) plus this file's git commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

MODELS = {
    "apertus-0.5b": "swiss-ai/Apertus-v1.1-0.5B",
    "apertus-1.5b": "swiss-ai/Apertus-v1.1-1.5B",
}

# Keep the legacy bulk-fetch set separate from opt-in families.
MODEL_REGISTRY = {**MODELS, "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B"}


@dataclass(frozen=True)
class Source:
    dataset: str
    config: str
    text_field: str = "text"


LANGS = ("en", "hi", "bn", "sw", "hi_latn")

SOURCES = {
    "en": Source("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "hi": Source("HuggingFaceFW/fineweb-2", "hin_Deva"),
    "bn": Source("HuggingFaceFW/fineweb-2", "ben_Beng"),
    "sw": Source("HuggingFaceFW/fineweb-2", "swh_Latn"),
    "hi_latn": Source("HuggingFaceFW/fineweb-2", "hin_Latn"),
}

# Belebele configs give the same passages in every language (FLORES-derived), so
# NLL on them is comparable across languages.
BELEBELE = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "sw": "swh_Latn",
    "hi_latn": "hin_Latn",
}

DEFAULT_SHARES = {"en": 0.50, "hi": 0.15, "bn": 0.15, "sw": 0.10, "hi_latn": 0.10}
SWAP_SHARES = {"en": 0.50, "hi": 0.10, "bn": 0.15, "sw": 0.15, "hi_latn": 0.10}

# Largest share any arm gives each language; sizes the fresh real slices.
MAX_SHARES = {lang: max(DEFAULT_SHARES[lang], SWAP_SHARES[lang]) for lang in LANGS}

# Opt-in boundaries over the existing prepared pools; never change MAX_SHARES.
# The sweep needs only gen0 and a disjoint, matching-share real gen1 control.
SHARE_SWEEP_SLICE_POLICY = "p2share-v1"
SHARE_SWEEP_MAX_SHARES = {"en": .58, "hi": .15, "bn": .15, "sw": .30, "hi_latn": .10}
SHARE_SWEEP_SLICES = 2
# Equal-budget real control for the 120M synthetic intervention (added 2026-11-17):
# generation 1 trains on legacy 30M slices 1-4 concatenated (fresh, disjoint from gen0's slice 0,
# a superset of native R1's slice 1). Only generation 1 is defined.
R120M_SLICE_POLICY = "p2-r120m-v1"
R120M_LEGACY_SLICES = (1, 4)  # first and last legacy slice index, inclusive


@dataclass(frozen=True)
class Arm:
    """How generation g >= 1 builds its training data."""

    name: str
    synthetic: str  # "none" | "all" | "en_only"
    real_fraction: float = 0.0  # share of each language's budget drawn from fresh real data
    accumulate: bool = False  # draw from real slice 0 plus every earlier synthetic set
    chained: bool = False  # init from previous generation's model instead of the base
    shares: dict = field(default_factory=lambda: dict(DEFAULT_SHARES))
    real_slice_policy: str = "legacy"  # opt-in only; historical boundaries remain the default

    @property
    def shares_id(self) -> str:
        return "swap" if self.shares == SWAP_SHARES else "default"

    def samples_langs(self) -> tuple[str, ...]:
        """Languages this arm's models must generate for the next generation."""
        if self.synthetic == "none":
            return ()
        if self.synthetic == "en_only":
            return ("en",)
        return LANGS


ARMS = {
    "R": Arm("R", synthetic="none"),
    "A": Arm("A", synthetic="all"),
    "A_chained": Arm("A_chained", synthetic="all", chained=True),
    "B": Arm("B", synthetic="all", accumulate=True),
    "C": Arm("C", synthetic="all", real_fraction=0.10),
    "D": Arm("D", synthetic="en_only"),
    "S": Arm("S", synthetic="all", shares=dict(SWAP_SHARES)),
    # Versioned gate identities; retain base initialization, never chained SFT.
    "P2_A": Arm("P2_A", synthetic="all"),
    "P2_R": Arm("P2_R", synthetic="none"),
    "P2_CAP": Arm("P2_CAP", synthetic="all"),
    "P2_Q0G": Arm("P2_Q0G", synthetic="all"),
    "P2_QG0": Arm("P2_QG0", synthetic="all"),
    "P2_B4E2": Arm("P2_B4E2", synthetic="all"),
    "P2_B1E2": Arm("P2_B1E2", synthetic="all"),
    "P2_B4E2_120M": Arm("P2_B4E2_120M", synthetic="all"),
    "P2_R_120M": Arm("P2_R_120M", synthetic="none", real_slice_policy="p2-r120m-v1"),
}


@dataclass(frozen=True)
class TrainCfg:
    lr: float = 2e-5
    warmup_frac: float = 0.02
    min_lr_frac: float = 0.1
    weight_decay: float = 0.1
    seq_len: int = 2048
    global_batch_tokens: int = 131072  # 64 x 2048
    micro_batch: int = 8
    grad_clip: float = 1.0
    compile: bool = False
    grad_ckpt: bool = False


@dataclass(frozen=True)
class SampleCfg:
    prefix_tokens: int = 32
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    gpu_memory_utilization: float = 0.85
    # Default concurrency capped throughput at ~47k tok/s although the KV cache fits ~6000
    # sequences of 553 tokens; small models need many more concurrent sequences.
    max_num_seqs: int = 2048
    max_num_batched_tokens: int = 32768
    engines: int = 1  # vLLM engines per GPU; >1 helps when sampling is CPU-bound (small models)
    close_capped: bool = True  # historical behavior: append EOS to continuations that hit the cap
    # q(hazard generation, content generation); "off" preserves the original sampler.
    stopping_mode: str = "off"  # "off" | "q0g" | "qg0"
    anchor_ckpt: str = ""  # empty: infer this run's gen0 checkpoint in sample.main

    def __post_init__(self):
        if self.stopping_mode not in ("off", "q0g", "qg0"):
            raise ValueError("stopping_mode must be off, q0g, or qg0")
        if self.stopping_mode != "off":
            if self.temperature != 1.0 or self.top_p != 1.0:
                raise ValueError("anchored stopping requires temperature=top_p=1")
            if self.close_capped:
                raise ValueError("anchored stopping requires close_capped=False (censored survivors)")
            if self.max_new_tokens < 1:
                raise ValueError("anchored stopping requires a positive max_new_tokens")
            if self.engines != 1:
                raise ValueError("anchored stopping currently supports exactly one vLLM engine")


@dataclass(frozen=True)
class Phase:
    name: str
    model: str
    arms: tuple[str, ...]
    seeds: tuple[int, ...]
    generations: int  # recursive generations after gen 0
    tokens_per_gen: int
    train: TrainCfg = TrainCfg()
    sample: SampleCfg = SampleCfg()
    run: str = ""  # run directory; phases sharing it extend each other's cells (pilot -> main-large)
    # Phase whose generation 0 must be copied into this run BEFORE run_cell. chain.py does
    # not interpret this field, so a direct run_cell on such a phase trains its own generation 0.
    gen0_source: str = ""

    @property
    def run_name(self) -> str:
        return self.run or self.name


PHASES = {
    # Pilot: measures real per-step cost and whether languages separate at all.
    # 1.5B: eager OOMs at micro 8; compiled micro 8 measured 45.6k tok/s, 55 GiB (bench 2026-11-03).
    # The pilot is the first two generations of main-large (same run dir), so nothing is thrown away.
    "pilot": Phase("pilot", "apertus-1.5b", ("R", "A", "A_chained", "B"), (0,), 2, 30_000_000,
                   train=TrainCfg(compile=True, micro_batch=8), run="large"),
    "main-small": Phase(
        "main-small", "apertus-0.5b", ("R", "A", "B", "D", "S"), (0,), 5, 30_000_000,
        train=TrainCfg(lr=3e-5, compile=True, micro_batch=8), run="main-small",
        sample=SampleCfg(engines=3),  # bench: 3 engines 119k tok/s vs 1 engine 59k (0.5B)
    ),
    # Reduced on 2026-11-03 to fit the registered compute limit: C is dropped, seed 1 keeps only the
    # hypothesis-carrying arms, and B at 1.5B stops at the pilot's 2 generations.
    "main-small-s1": Phase(
        "main-small-s1", "apertus-0.5b", ("R", "A", "S", "D"), (1,), 5, 30_000_000,
        train=TrainCfg(lr=3e-5, compile=True, micro_batch=8), run="main-small",
        sample=SampleCfg(engines=3),  # bench: 3 engines 119k tok/s vs 1 engine 59k (0.5B)
    ),
    "main-large": Phase("main-large", "apertus-1.5b", ("R", "A", "D"), (0,), 5, 30_000_000,
                        train=TrainCfg(compile=True, micro_batch=8), run="large"),
    # Tiny end-to-end check of the whole pipeline before the pilot.
    "smoke": Phase(
        "smoke", "apertus-0.5b", ("R", "A", "B", "C", "D", "S", "A_chained"), (0,), 1, 600_000,
        sample=SampleCfg(max_new_tokens=128),
    ),
}

# Phase 2 gate. Each run name is new; only native A/R intentionally share gen0. The
# other gate phases start from a copy of the native 30M gen0 and change generation 1 only.
_P2_TRAIN = TrainCfg(lr=3e-5, compile=True, micro_batch=8)
_P2_SAMPLE = SampleCfg(engines=3)
_P2_CAP = SampleCfg(max_new_tokens=1536, close_capped=False, engines=3)
_P2_SOURCE = "p2gate-native-v1"

PHASES[_P2_SOURCE] = Phase(
    _P2_SOURCE, "apertus-0.5b", ("P2_A", "P2_R"), (0,), 1, 30_000_000,
    train=_P2_TRAIN, sample=_P2_SAMPLE,
)
for _name, _arm, _sample, _train, _tokens, _generations in (
    ("p2gate-capfix-v1", "P2_CAP", _P2_CAP, _P2_TRAIN, 30_000_000, 1),
    ("p2gate-q0g-v1", "P2_Q0G", replace(_P2_CAP, stopping_mode="q0g", engines=1,
                                       gpu_memory_utilization=.65), _P2_TRAIN, 30_000_000, 1),
    ("p2gate-qg0-v1", "P2_QG0", replace(_P2_CAP, stopping_mode="qg0", engines=1,
                                       gpu_memory_utilization=.65), _P2_TRAIN, 30_000_000, 1),
    ("p2gate-b4eta2-fixed30m-v1", "P2_B4E2", _P2_SAMPLE,
     replace(_P2_TRAIN, global_batch_tokens=524288, lr=6e-5), 30_000_000, 1),
    ("p2gate-b1eta2-v1", "P2_B1E2", _P2_SAMPLE,
     replace(_P2_TRAIN, lr=6e-5), 30_000_000, 1),
    ("p2gate-b4eta2-fresh120m-v1", "P2_B4E2_120M", _P2_SAMPLE,
     replace(_P2_TRAIN, global_batch_tokens=524288, lr=6e-5), 120_000_000, 1),
    # Optional extensions: g1 consumes q(0,0); g2 first tests the factorization.
    # Separate runs prevent g1-only done/sample records from skipping generation.
    ("p2gate-capfix-g2-v1", "P2_CAP", _P2_CAP, _P2_TRAIN, 30_000_000, 2),
    ("p2gate-q0g-g2-v1", "P2_Q0G", replace(_P2_CAP, stopping_mode="q0g", engines=1,
                                          gpu_memory_utilization=.65), _P2_TRAIN, 30_000_000, 2),
    ("p2gate-qg0-g2-v1", "P2_QG0", replace(_P2_CAP, stopping_mode="qg0", engines=1,
                                          gpu_memory_utilization=.65), _P2_TRAIN, 30_000_000, 2),
):
    PHASES[_name] = Phase(_name, "apertus-0.5b", (_arm,), (0,), _generations, _tokens,
                          train=_train, sample=_sample, gen0_source=_P2_SOURCE)

# Added 2026-11-17: equal-budget real control for
# p2gate-b4eta2-fresh120m-v1 -- same recipe (4x batch, 2x LR), 120M fresh REAL tokens.
PHASES["p2gate-r120m-v1"] = Phase(
    "p2gate-r120m-v1", "apertus-0.5b", ("P2_R_120M",), (0,), 1, 120_000_000,
    train=replace(_P2_TRAIN, global_batch_tokens=524288, lr=6e-5), sample=_P2_SAMPLE,
    gen0_source=_P2_SOURCE)

# Prospective addenda D and E. D uses the native R arm and its legacy slice/order.
MATCHED_REAL = "acl-r30matched-v1"
APERTUS_REPLAY_REVISION = "1b7276176e564fc0cc7d7c3b991a8d653c8b8792"
QWEN_PHASE = "acl-qwen-v1"
QWEN_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
PHASES[MATCHED_REAL] = Phase(MATCHED_REAL, "apertus-0.5b", ("P2_R",), (0,), 1, 30_000_000,
                             train=replace(_P2_TRAIN, global_batch_tokens=524288, lr=6e-5))
PHASES[QWEN_PHASE] = Phase(QWEN_PHASE, "qwen2.5-1.5b", ("A","R"), (0,1), 2, 30_000_000,
                           train=TrainCfg(compile=True), sample=SampleCfg(engines=1))

# Added 2026-11-16 (Phase 2 run): the native gate recipe at seeds 1 and 2 in its own run,
# so Phase 2 measures its own seed band (teacher + sampling + training order) for the kill rule.
PHASES["p2seed-native-v1"] = Phase(
    "p2seed-native-v1", "apertus-0.5b", ("P2_A", "P2_R"), (1, 2), 1, 30_000_000,
    train=_P2_TRAIN, sample=_P2_SAMPLE,
)

# English compensates for Swahili; Hindi/Bengali/romanized Hindi stay 15/15/10%.
# Gen0 and gen1 shares vary together. Each fresh namespace contains its own
# teacher, native replacement A1, and matching-share real R1. No recursive g2.
# Existing shares_id semantics are safe here because each share has its own run.
for _sw_id, _en, _sw in (("02", .58, .02), ("05", .55, .05),
                         ("10", .50, .10), ("30", .30, .30)):
    _shares = {"en": _en, "hi": .15, "bn": .15, "sw": _sw, "hi_latn": .10}
    _arms = (f"P2_SW{_sw_id}_A", f"P2_SW{_sw_id}_R")
    for _arm, _synthetic in zip(_arms, ("all", "none")):
        ARMS[_arm] = Arm(_arm, synthetic=_synthetic, shares=dict(_shares),
                         real_slice_policy=SHARE_SWEEP_SLICE_POLICY)
    _name = f"p2share-sw{_sw_id}-v1"
    PHASES[_name] = Phase(_name, "apertus-0.5b", _arms, (0,), 1, 30_000_000,
                          train=_P2_TRAIN, sample=_P2_SAMPLE)

# Added 2026-11-16: a second seed at the share-sweep
# endpoints (2% and 30% Swahili). Own run namespace, own teacher, same arms and recipe as
# p2share-sw02/sw30-v1; p2seed- prefix keeps them out of the seed-0 share fit.
for _sw_id in ("02", "30"):
    _src = PHASES[f"p2share-sw{_sw_id}-v1"]
    PHASES[f"p2seed-sw{_sw_id}-v1"] = Phase(
        f"p2seed-sw{_sw_id}-v1", _src.model, _src.arms, (1,), _src.generations,
        _src.tokens_per_gen, train=_src.train, sample=_src.sample)

# Added 2026-11-17: a second seed of the
# Phase 1 1.5B headline (arms A and R, five generations), identical recipe to main-large, own run
# namespace.
_large = PHASES["main-large"]
PHASES["p2seed-large-v1"] = Phase(
    "p2seed-large-v1", _large.model, ("A", "R"), (1,), _large.generations, _large.tokens_per_gen,
    train=_large.train, sample=_large.sample)

# Real tokens to collect per language: one fresh slice per generation (gen 0..5),
# each sized for the largest share, at the largest tokens_per_gen of any phase.
MAX_GENERATIONS = 5
MAX_TOKENS_PER_GEN = 30_000_000
HELDOUT_DOCS = 1000
HELDOUT_MAX_TOKENS = 1024
PREFIX_DOCS = 60_000


SLICE_HEADROOM = 1.05  # docs are whole, so a slice holds slightly less than its nominal size


def real_slice_tokens(lang: str, tokens_per_gen: int = MAX_TOKENS_PER_GEN, *,
                      policy: str = "legacy") -> int:
    """Nominal slice size, with an explicit version for newly allocated boundaries.

    Default arguments retain the historical multiplication and integer rounding.
    p2share-v1 uses a common envelope for the 2/5/10/30% Swahili experiments;
    its two slices reuse the prepared pool without collecting more documents.
    """
    if policy == "legacy":
        shares = MAX_SHARES
    elif policy == SHARE_SWEEP_SLICE_POLICY:
        shares = SHARE_SWEEP_MAX_SHARES
    else:
        raise ValueError(f"unknown real-slice policy: {policy!r}")
    return int(shares[lang] * tokens_per_gen * SLICE_HEADROOM)


def real_pool_tokens(lang: str) -> int:
    return real_slice_tokens(lang) * (MAX_GENERATIONS + 1)


def phase_with(phase: Phase, **kw) -> Phase:
    return replace(phase, **kw)

# Addendum F (registered 2026-12-24): extra real pre-exposure before the
# native generation-1 protocol. P adds N fresh hi-Latn tokens, C the same N fresh English tokens.
# Addenda F to K ran on A100-80GB GPUs; everything earlier ran on H100s.
EXPOSURE_PHASES = {"acl-exposure-p-v1": "hi_latn", "acl-exposure-c-v1": "en"}
EXPOSURE_MAX_TOKENS = 60_000_000
EXPOSURE_MIN_TOKENS = 20_000_000
for _name in EXPOSURE_PHASES:
    PHASES[_name] = Phase(_name, "apertus-0.5b", ("P2_A", "P2_R"), (0, 1), 1, 30_000_000,
                          train=_P2_TRAIN, sample=_P2_SAMPLE)

# Addendum H (registered 2026-12-24): F's recipe with Devanagari Hindi (recency
# control) and Swahili pre-exposure; F's own phases run seed 1. EXPOSURE_PHASES (F) is unchanged.
EXPOSURE_H_PHASES = {"acl-exposure-phi-v1": "hi", "acl-exposure-psw-v1": "sw"}
EXPOSURE_ALL_PHASES = {**EXPOSURE_PHASES, **EXPOSURE_H_PHASES}
for _name in EXPOSURE_H_PHASES:
    PHASES[_name] = Phase(_name, "apertus-0.5b", ("P2_A", "P2_R"), (0, 1), 1, 30_000_000,
                          train=_P2_TRAIN, sample=_P2_SAMPLE)

# Addendum G (registered 2026-12-24): E's protocol at generation 1 with
# Qwen2.5-0.5B base (second size, second family). Pools are E's (byte-identical tokenizer), replayed and
# hash-checked against E's snapshot. Peak LR 3e-5 (the Apertus-0.5B value).
QWEN05_PHASE = "acl-qwen05-v1"
QWEN05_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
MODEL_REGISTRY["qwen2.5-0.5b"] = "Qwen/Qwen2.5-0.5B"
PHASES[QWEN05_PHASE] = Phase(QWEN05_PHASE, "qwen2.5-0.5b", ("A", "R"), (0, 1, 2), 1, 30_000_000,
                             train=TrainCfg(lr=3e-5, compile=True), sample=SampleCfg(engines=1))

# Addendum I (registered 2026-12-24): G's Qwen2.5-0.5B trajectories continued through
# generation 5 (reset-to-base A, fresh-real R on legacy slices 2-5). Own run directory; generations 0-1 are G's cells,
# copied in. Pools are G's, with train.bin extended to Phase 1's six slices.
QWEN05LONG_PHASE = "acl-qwen05long-v1"
PHASES[QWEN05LONG_PHASE] = Phase(QWEN05LONG_PHASE, "qwen2.5-0.5b", ("A", "R"), (0, 1, 2), 5, 30_000_000,
                                 train=TrainCfg(lr=3e-5, compile=True), sample=SampleCfg(engines=1))

# Addendum J (registered 2026-12-24): E's protocol at generation 1 with Qwen2.5-3B base
# (third Qwen size; Qwen Research License, not Apache-2.0). Pools are E's (byte-identical tokenizer), replayed and
# checked against E's snapshot. Peak LR 2e-5 (E's 1.5B value). The micro-batch / activation-checkpointing plan is
# chosen by J's registered probe and applied at run time (same effective batch).
QWEN3B_PHASE = "acl-qwen3b-v1"
QWEN3B_REVISION = "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
MODEL_REGISTRY["qwen2.5-3b"] = "Qwen/Qwen2.5-3B"
PHASES[QWEN3B_PHASE] = Phase(QWEN3B_PHASE, "qwen2.5-3b", ("A", "R"), (0, 1, 2), 1, 30_000_000,
                             train=TrainCfg(lr=2e-5, compile=True), sample=SampleCfg(engines=1))

# Addendum K (registered 2026-12-24): second seeds for J (Qwen2.5-3B seed 1, phase
# acl-qwen3b-v1) and H's P_sw (seed 1, phase acl-exposure-psw-v1). No new phase; both run under their parents'
# phases.
