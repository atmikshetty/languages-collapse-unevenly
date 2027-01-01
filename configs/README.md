# Experiment configurations

`src/collapse/config.py` is the single source of truth; these JSON files are exported from it with
`python tools/export_configs.py` (the tests fail if they drift). Each phase lists its model, arms, seeds,
generations, token budget per generation, and full training and sampling settings.

| File | Phases | Paper |
|---|---|---|
| `common.json` | languages, FineWeb sources, Belebele configs, mixture shares, held-out sizes | §3 |
| `phase1.json` | `smoke`, `pilot`, `main-small`, `main-small-s1`, `main-large` | §3–5 (main results) |
| `phase2.json` | `p2gate-*` (native recipe; sampler, stopping, batch/LR and 120M interventions; 120M real control), `p2seed-*` (seed bands, second 1.5B seed), `p2share-*` (Swahili share sweep) | §5–6, appendices |
| `addendum_d.json` | `acl-r30matched-v1` | Addendum D (matched-recipe real control) |
| `addendum_e.json` | `acl-qwen-v1` | Addendum E (Qwen2.5-1.5B replication) |
| `addendum_f.json` | `acl-exposure-p-v1`, `acl-exposure-c-v1` | Addendum F (romanized-Hindi pre-exposure, P vs C); pre-exposure pools and stages in `src/collapse/exposure.py` |
| `addendum_g.json` | `acl-qwen05-v1` | Addendum G (Qwen2.5-0.5B, generation 1); stages in `src/collapse/qwen05.py` |
| `addendum_h.json` | `acl-exposure-phi-v1`, `acl-exposure-psw-v1` | Addendum H (Devanagari-Hindi recency control, exploratory Swahili; F's P and C at seed 1 run under F's phases); `src/collapse/exposure_h.py` |
| `addendum_i.json` | `acl-qwen05long-v1` | Addendum I (Qwen2.5-0.5B, generations 2–5; generations 0–1 are G's cells); `src/collapse/qwen05_long.py` |
| `addendum_j.json` | `acl-qwen3b-v1` | Addendum J (Qwen2.5-3B, generation 1; Qwen Research License); `src/collapse/qwen3b.py` |

Addendum K adds no phase: its second seeds run under J's `acl-qwen3b-v1` (seed 1) and H's `acl-exposure-psw-v1`
(seed 1) with their parents' code.

## Arms (what generation g ≥ 1 trains on)

| Arm | Training data at g ≥ 1 |
|---|---|
| R | fresh real data each generation (control; no recursion) |
| A | 100% the previous generation's own samples, reset to the base model each generation |
| A_chained | as A, but continues from the previous generation's model (pilot only) |
| B | fixed budget drawn from real slice 0 plus every earlier synthetic set (accumulate) |
| C | 90% own samples + 10% fresh real (smoke test only; no released results) |
| D | English from own samples, other varieties fresh real (spill from English) |
| S | as A with the Hindi and Swahili shares swapped (H1 share test) |
| P2_* | Phase 2 variants of A/R; every released run has one recursive generation (versioned identities; see `phase2.json`) |

The phase name is also the run directory under `results/runs/` (phases `pilot` and `main-large` share
`large/`; `main-small` and `main-small-s1` share `main-small/`).
