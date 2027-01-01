# Released results: data dictionary

Use `make numbers` and `make figures` to reproduce the analysis from the archived evaluations and audit summaries. Repeating data collection or training requires additional inputs.
License: CC BY 4.0 (see `../LICENSE-DATA`), except the Qwen2.5-3B files of Addenda J and K (see below). Total
size about 89 MB, about 930 files.

**Qwen2.5-3B (Addenda J and K).** Qwen2.5-3B is released under the Qwen Research License Agreement
(non-commercial research and evaluation use only), not Apache 2.0. Its files here are `runs/acl-qwen3b-v1/`
(J's seed 0 and K's seed 1), `audit/acl/qwen3b/`, `audit/acl/acl-qwen3b-v1.{snapshot,plan}.json`,
`derived/qwen3b_endpoints.json` and `numbers/numbers_qwen3b.json` (Addendum J), and
`audit/acl/acl-seeds-k-v1.qwen3b.snapshot.json`, `audit/acl/seeds_k/`, `derived/seeds_k_endpoints.json` and
`numbers/numbers_seeds_k.json` (Addendum K; the last three also hold K's Apertus Swahili pre-exposure results and
are covered as a whole): per-document evaluation losses, training and sampling records and summary statistics. They are released for
research and evaluation under the terms of that license. No 3B weights, checkpoints, generated samples or other
derivatives of the model are released.

**Not released:** raw generated text (`samples_<lang>.jsonl`) and sampled token arrays
(`synth_<lang>.npz`), because the romanized-Hindi web data contains explicit adult content; token ids of
the real held-out documents; model checkpoints; internal notes.
Real documents are identified by FineWeb stream index and SHA-1 of their text, so they can be
re-fetched from the public datasets with `src/collapse/data.py`.

Languages (keys used everywhere): `en` English (FineWeb-Edu `sample-10BT`), `hi` Hindi Devanagari,
`bn` Bengali, `sw` Swahili, `hi_latn` romanized Hindi (FineWeb-2 `hin_Deva`, `ben_Beng`, `swh_Latn`,
`hin_Latn`). NLL is in nats; "bits/byte" divides summed nats by summed UTF-8 bytes times ln 2.

## `runs/` — one directory per generation of every reported run (82 MB, 191 generation records)

Of the 191 generation records, six reuse the Phase 2 baseline and nine carry over from Addendum G into I.
There are 176 distinct generation evaluations and eight more evaluations before generation 0 in the exposure study.

Layout: `runs/<run>/<model>/<cell>/` where `<cell>` is `gen0-<shares>-s<seed>` (the shared generation 0,
trained on real data) or `<arm>-s<seed>/gen<g>` (generation g ≥ 1 of one arm). Addenda F, H and K add `pre-<lang>-s<seed>`, the
pre-exposed checkpoint's held-out evaluation before generation 0 (`eval.json` without Belebele, and a
`done.json` with `phase`, `lang`, `seed`, `init`, `tokens`, `train_cfg`, `order_seed`, `train`, timings and
`eval_summary`). Run names match phases in
`../configs/` (`large` holds the 1.5B pilot and main run; `main-small` both 0.5B seeds).

| Run | Model | Contents | Paper |
|---|---|---|---|
| `main-small` | Apertus-0.5B | R, A, D, S (seeds 0 and 1), 5 generations; B (seed 0), generation 1 only | main results, H1–H3 |
| `large` | Apertus-1.5B | R, A, D (5 gens), B, A_chained (2 gens), seed 0 | main results |
| `p2seed-large-v1` | Apertus-1.5B | A, R seed 1, 5 generations | second 1.5B seed |
| `p2gate-native-v1` | 0.5B | native-recipe A/R gen 1, position metrics, curvature probes | Phase 2 gate |
| `p2gate-capfix-v1`, `p2gate-qg0-v1` | 0.5B | sampler fixes (uncapped continuations; anchored stopping) | interventions |
| `p2gate-b1eta2-v1`, `p2gate-b4eta2-fixed30m-v1` | 0.5B | 2× LR; 4× batch + 2× LR | interventions |
| `p2gate-b4eta2-fresh120m-v1`, `p2gate-r120m-v1` | 0.5B | 120M synthetic budget and its equal-budget real control | data value |
| `p2seed-native-v1` | 0.5B | native recipe, seeds 1–2 | seed band |
| `p2share-sw{02,05,10,30}-v1`, `p2seed-sw{02,30}-v1` | 0.5B | Swahili share sweep (2/5/10/30%), second seed at 2% and 30% | share sweep |
| `acl-r30matched-v1` | 0.5B | Addendum D: native replay (`native/`) and matched-recipe R30 | Addendum D |
| `acl-qwen-v1` | Qwen2.5-1.5B | Addendum E: A and R, seeds 0–1, 2 generations | Addendum E |
| `acl-exposure-p-v1`, `acl-exposure-c-v1` | 0.5B | Addendum F: pre-exposure on N fresh real hi-Latn (P) or English (C) tokens, then native gen 0, A1 and R1 from that checkpoint; seed 0 (F) and seed 1 (added by Addendum H); A100-80GB | Addenda F, H |
| `acl-qwen05-v1` | Qwen2.5-0.5B | Addendum G: gen 0, then A1 and R1 from the base, seeds 0–2 (generation 1 only); E's data pools; A100-80GB | Addendum G |
| `acl-exposure-phi-v1`, `acl-exposure-psw-v1` | 0.5B | Addendum H: the same design with pre-exposure on N fresh real Devanagari Hindi (P_hi; seeds 0–1) or Swahili (P_sw; seed 0, exploratory) tokens; P_sw seed 1 added by Addendum K; A100-80GB | Addenda H, K |
| `acl-qwen05long-v1` | Qwen2.5-0.5B | Addendum I: G's trajectories continued to generation 5, seeds 0–1. The directory also holds G's generation-0 and generation-1 cells, from which I continued (seeds 0–2); their records equal G's, except that the A generation-1 `done.json` of seeds 0–1 also records the sampling for generation 2; A100-80GB | Addendum I |
| `acl-qwen3b-v1` | Qwen2.5-3B | Addendum J: gen 0, then A1 and R1 from the base, seed 0 (generation 1 only); seed 1 added by Addendum K with J's code and frozen memory plan; E's data pools; A100-80GB; Qwen Research License (see above) | Addenda J, K |

### `eval.json` — per-document held-out losses (the basis of every erosion number)
Top-level keys are languages. For each language:

| Field | Type | Meaning |
|---|---|---|
| `nll`, `nll_tail`, `nll_head` | float | token-weighted mean NLL over all / tail / non-tail held-out documents |
| `doc_sum` | float[1000] | summed NLL (nats) of each held-out document's target tokens |
| `doc_n` | int[1000] | target count per document (Apertus uses `heldout/<lang>.npz:n_targets`, Qwen uses its own `heldout_units.n_targets`) |
| `doc_nll` | float[1000] | `doc_sum / doc_n` |
| `tail` | bool[1000] | document is in the pre-registered tail (10% lowest word typicality) |
| `belebele` | object | `passage_nll` (mean NLL per token over deduplicated Belebele passages), `acc` (multiple-choice accuracy), `n_q` (questions) |
| `heldout_units` | object | Qwen runs only: per-document `n_bytes`, `truncated`, `tail`, `text_sha1`, `stream_index`, `n_targets`, plus the 100-document shared-prefix window (`shared_tail_bytes`, `shared_tail_sha256`) |
| `shared_tail_sum` | float[100] | Qwen runs only: NLL on the shared tail window |

### `train.json` — training record
`gen`, `arm`, `seed`, `phase`, `run`, `model`, `init` (initial checkpoint), `train_cfg` (as in
`configs/`), `tokens_per_gen`, `mix_counts[lang]` (`docs`, `loss_tokens`, `real_docs`,
`real_loss_tokens`), `train` (`steps`, `rows`, `train_tokens`, `first_loss`, `final_loss`, per-step
`loss_curve` and `lr_curve`, `tok_per_s`, `seconds`), timings (`load_s`, `train_s`, `eval_s`),
`eval_summary[lang]` (`nll`, `nll_tail`, `nll_head`, `bb_nll`, `bb_acc`), `gpu_free_gib_before_sample`.

### `sample_stats.json` — sampling throughput (generations that sample)
Per language: `docs`, `loss_tokens`, `requests`, `mean_len`, `seconds`, `tok_per_s`, `rounds`.

### `synth_stats.json` — statistics of the generated text (no text)
Per language: `n_docs`, `n_words`, `types`, `distinct_1/2/3`, `zipf` (fitted exponent), `rare_survival`
(share of rare real-vocabulary words that appear in the samples), `rare_survival_control` (same for a real reference sample targeting the generated word count, limited by the available slice), `script_fraction` (share of letters in the variety's expected Unicode script, over the first 2000
samples; NaN when any of those samples contains no letters).

### Other per-generation files
| File | Meaning |
|---|---|
| `done.json` | `train.json`, the evaluation summary, `sample` and `synth_stats` merged, plus total time; its presence marks a finished generation |
| `eval_positions.json` | `eval.json` plus `position_metrics` (per-document NLL by token-position bucket, EOS vs content) |
| `curvature_*.json` | Hutchinson trace probes of the loss Hessian on the last transformer blocks (exploratory) |
| `gate_gen0_manifest.json`, `sampler_manifest.json` | provenance of a cloned generation 0 and of the sampler settings |
| `vllm_finish.json` | Qwen generation 0 (Addenda E, G, J and K): counts of samples ending in EOS vs the 512-token cap |
| `input_snapshot.sha256` | SHA-256 of the frozen inputs bound to an addendum run |

## `heldout/` — held-out document metadata (280 KB)
`<lang>.npz`, 1000 documents per variety, aligned with `eval.json` arrays: `n_targets`, `n_bytes`,
`n_chars`, `n_words`, `ends_with_eos`, `full_len`, `stored_len`, `hit_max_doc_cap`, `stream_index`,
`n_bytes_source`, `decode_matches_source`, `n_replacement_chars`, `n_inner_special_tokens`, `text_sha1`,
`tail`. `<lang>.meta.json`: dataset revision, tokenizer snapshot, shuffle seed and verification against
the saved evaluations. The `npz_sha256` field checks the distributed file. The
`source_npz_sha256` field identifies the original archive before token IDs and offsets were removed.

## `data_meta/` — real-data pools
`data_meta.json` and `<lang>.json`: training-pool documents and tokens, held-out, prefix and tail document
counts, word types and rare-vocabulary size per variety.

## `audit/` — outputs of the audit scripts (inputs to the paper analysis)
| File | Script or study stage | Used for |
|---|---|---|
| `phase1/units.json` | `scripts/phase1_units.py` | erosion in tokens, bytes, characters, words and relative units, with CIs; arms B, D, S slopes |
| `phase1/belebele.json` | `scripts/phase1_belebele.py` | Belebele total-nat erosion and passage counts. The 13 conflicts retain SHA-256 hashes of both UTF-8 strings instead of the passages |
| `phase1/seed_audit.json` | `scripts/phase1_seed_audit.py` | independence of the two 0.5B seeds |
| `phase1/SUMMARY.json` | Phase 1 summary tables | inputs to `derived/numbers.json` |
| `acl/acl-r30matched-v1.snapshot.json`, `acl-qwen-v1.snapshot.json`, `r30-replay.candidate.json` | `scripts/freeze_acl_snapshot.py`, `scripts/preflight_r30.py` | frozen-input hashes for Addenda D and E |
| `acl/d-fresh-pair-result.json`, `qwen-retry-endpoints.json` | `analysis/acl_endpoints.py` at collection time | registered endpoints as first computed |
| `acl/qwen_heldout_audit.json`, `qwen-gen1-prefix-denominator.json` | `scripts/prepare_qwen.py` | Qwen held-out window audit |
| `acl/exposure/prep-receipt-*.json`, `receipts/{prep_receipt,hi_latn,en}.json` | Data preparation | Addendum F pool replay hashes (matched to the D snapshot), consumed rows, fresh-pool filters, N and SHA-256 of each fresh array |
| `acl/exposure/{p,c}-s0-{pre_g0,a1r1}-*.json` | Training and evaluation | Addendum F stage receipts: GPU, elapsed time and the stage's `done.json` records |
| `acl/exposure/collect-*.json`, `seed1-refused-*.json` | Run records | SHA-256 of every collected run file; the decision to exclude seed 1 from Addendum F |
| `acl/acl-qwen05-v1.snapshot.json`, `acl/qwen05/prep-receipt-*.json` | Data preparation | Addendum G frozen inputs: pinned 0.5B base hashes, CPU forward check, the 61 pool files, and the replay checks against Addendum E (51 files by hash, held-out units and summaries by content) |
| `acl/qwen05/{g0,r1,a1}-s{0,1,2}-*.json` | Training and evaluation | Addendum G stage receipts: GPU, elapsed time, the stage's `done.json` records and (gen 0) `vllm_finish` counts |
| `acl/qwen05/seed-plan-*.json`, `collect-*.json` | Run records | the registered seed rule after the pilot (seeds 1 and 2 admitted); SHA-256 of all 120 collected run files |
| `acl/exposure_h/prep-receipt-*.json`, `receipts/{prep_receipt,en,hi,hi_latn,sw}.json` | Data preparation | Addendum H pool replay hashes (matched to the D snapshot), fresh English and hi-Latn pools byte-identical to F's, fresh hi and sw pools: N, filters and SHA-256 of each fresh array |
| `acl/exposure_h/{phi,p,c,psw}-s{0,1}-{pre_g0,a1r1}-*.json` | Training and evaluation | Addendum H stage receipts: GPU, elapsed time and the stage's `done.json` records |
| `acl/exposure_h/admission.json`, `item4.json`, `collect-*.json` | Run records | the decisions to include items 1–3 and the exploratory P_sw arm; SHA-256 of the collected run files (interim and final collect) |
| `acl/acl-qwen05long-v1.snapshot.json`, `acl/qwen05long/prep-receipt-*.json`, `g-inputs-verified-*.json` | Data preparation | Addendum I frozen inputs: pinned 0.5B base hashes, CPU forward check, G's pools checked against their hashes, and G's generation-0 and generation-1 cells checked against G's collect receipt before they were installed |
| `acl/qwen05long/{s1,a2,a3,a4,a5,r2,r3,r4,r5}-s{0,1}-*.json` | Run records | Addendum I stage receipts (`s1` samples from G's A generation 1; `a<g>` trains, evaluates and samples generation g; `r<g>` is control generation g): GPU, elapsed time and `done.json` records |
| `acl/qwen05long/seed-plan-*.json`, `collect-*.json` | Run records | the registered seed rule (seed 2 refused); SHA-256 of all 285 run files and character counts of the decoded held-out windows |
| `acl/acl-qwen3b-v1.snapshot.json`, `acl/qwen3b/prep-receipt-*.json` | Data preparation | Addendum J frozen inputs: pinned 3B base blob IDs and shard SHA-256s, the license file, CPU forward check, and the replay of E's pools (51 files by hash, held-out units and summaries by content) |
| `acl/acl-qwen3b-v1.plan.json`, `acl/qwen3b/probe-*.json` | Memory probe | the registered memory probe (three candidate plans, peak memory, throughput) and the frozen plan with the seed-0 timeouts |
| `acl/qwen3b/{g0,r1,a1}-s0-*.json`, `seed-plan-*.json`, `collect-*.json` | Run records | Addendum J stage receipts; the registered seed rule after the pilot (no further seed admitted); SHA-256 of all 202 volume files, including the checkpoint weights that were not downloaded |
| `acl/acl-seeds-k-v1.qwen3b.snapshot.json`, `acl/seeds_k/prep-qwen3b-receipt-*.json`, `receipts/k1_prep_receipt.json` | Data preparation (the receipt copy at collection) | Addendum K1 frozen inputs: J's preparation rerun (pinned 3B base, E's pools replayed), with the 60 files that carry no timestamp equal to J's frozen snapshot |
| `acl/seeds_k/prep-psw-receipt-*.json`, `receipts/{prep_receipt,en,hi,hi_latn,sw}.json` | Data preparation (the receipt copies at collection) | Addendum K2 pool replay (H's preparation): the D-snapshot pools, F's fresh pools and H's fresh sw and hi pools reproduced byte for byte |
| `acl/seeds_k/admission.json` | Run selection | the decision to include K1 and K2, recorded after both preparations and before training |
| `acl/seeds_k/{k1-g0,k1-r1,k1-a1,k2-pre_g0,k2-a1r1}-s1-*.json`, `collect-*.json` | Run records | Addendum K stage receipts: GPU, elapsed time, the stage's `done.json` records (and K1 gen-0 `vllm_finish` counts); SHA-256 of all 352 volume files, including the checkpoint weights that were not downloaded |

Some audits used raw samples that are absent from the release. The analysis scripts use the archived audit outputs directly.

## `derived/` — intermediate paper numbers
`numbers.json` (Phase 1/2 summary numbers; from `SUMMARY.json` and the Phase 2 analysis),
`extras.json` (exposure, Belebele and curvature extras; needs FineWeb-2 language counts and the
tokenizer), `r120m.json` (equal-budget 120M comparison; regenerated by `analysis/r120m_compare.py`),
`seed1_large.json` (second 1.5B seed; regenerated by `analysis/seed1_large_compare.py`),
`exposure_endpoints.json` (the registered Addendum F analysis: inventory, recipe identity checks, erosion,
multiples, primary and S1–S3, manipulation check, levels, historical native cells; regenerated by
`analysis/exposure_endpoints.py`), `qwen05_endpoints.json` (the registered Addendum G analysis: inventory,
native-window erosion and multiples per seed and pooled, primary, orderings, jointly complete documents with the
paired Apertus-0.5B comparison, shared-prefix sensitivity, descriptives; regenerated by
`analysis/qwen05_endpoints.py`), `exposure_endpoints_s01.json` (Addendum F's registered analysis on seeds 0–1,
which is Addendum H's pooled replication; also written by `analysis/exposure_endpoints.py`),
`exposure_h_endpoints.json` (the registered Addendum H analysis: primary D and H-S1/S2, the seed-1 replication
of F, manipulation check, run-to-run check, exploratory P_sw; regenerated by `analysis/exposure_h_endpoints.py`),
`qwen05_long_endpoints.json` (the registered Addendum I analysis: pooled and per-seed five-generation per-byte
slope multiples, orderings, jointly complete and shared-window checks, per-generation multiples, other units,
the Apertus-0.5B comparison; regenerated by `analysis/qwen05_long_endpoints.py`) and `qwen3b_endpoints.json`
(the registered Addendum J analysis: generation-1 multiples and erosion, orderings, jointly complete and
shared-window checks, the descriptive size trend over Addenda G, E and J; regenerated by
`analysis/qwen3b_endpoints.py`, Qwen Research License) and `seeds_k_endpoints.json` (the registered Addendum K
analysis: K1, J's rule on Qwen2.5-3B seeds 0–1 pooled and on seed 1 alone, with orderings, jointly complete and
shared-window checks, descriptives and the size trend; K2, the registered D_sw at seed 1 and pooled, Swahili's
absolute and multiple change, the comparison with romanized Hindi, manipulation check and levels;
regenerated by `analysis/seeds_k_endpoints.py`, Qwen Research License). `qwen3b_endpoints.json` and
`exposure_h_endpoints.json` stay J and H as reported: their scripts skip the seed-1 cells that Addendum K added to
the same run directories.

## `numbers/` — every number the paper quotes
| File | Produced by | Contents |
|---|---|---|
| `numbers_main.json` | `analysis/analysis_main.py` | per-unit erosion slopes and English multiples for all four series, Belebele multiples, rare-word survival, exposure ranks, arms B/D/S, Phase 2 interventions and share sweep |
| `numbers_v2.json` | `analysis/analysis_v2.py` | registered H1–H3 tests, token-budget and optimizer comparisons, position and sample audits |
| `numbers_gpu.json` | `analysis/gpu_numbers.py` | Addendum D (matched control) and E (Qwen replication) endpoints |
| `numbers_exposure.json` | `analysis/exposure_numbers.py` | Addendum F: N, fresh-pool sizes, primary and S1–S3, multiples, erosion, manipulation check, levels |
| `numbers_qwen05.json` | `analysis/qwen05_numbers.py` | Addendum G: status, pooled and per-seed multiples and erosion at generation 1, orderings, jointly complete and shared-window checks, descriptives |
| `numbers_exposure_h.json` | `analysis/exposure_h_numbers.py` | Addendum H: N, fresh pools, primary D and H-S1/S2, seed-1 replication and F's rules on seeds 0–1, erosion and multiples per condition-seed, manipulation check, run-to-run check, exploratory P_sw |
| `numbers_qwen05_long.json` | `analysis/qwen05_long_numbers.py` | Addendum I: status, pooled and per-seed five-generation slope multiples, orderings, per-generation multiples and erosion, other units, jointly complete and shared-window checks, Apertus-0.5B comparison |
| `numbers_qwen3b.json` | `analysis/qwen3b_numbers.py` | Addendum J (Qwen Research License): status (single-seed), generation-1 multiples and erosion, orderings, jointly complete and shared-window checks, size trend (descriptive), memory plan, license and model pins |
| `numbers_seeds_k.json` | `analysis/seeds_k_numbers.py` | Addendum K (Qwen Research License): K1 pooled and seed-1 decisions, multiples and erosion per seed, secondaries, descriptives and size trend; K2 primary D_sw at seed 1, pooled D_sw, Swahili's change, P_sw multiples, manipulation check and levels |
| `numbers_mechanism.json` | `analysis/analysis_mechanism.py` | exploratory: teacher-coverage regressions over 195 transfers (and with sampler or Qwen cells), post-run diagnostics (including the fixed-mix checks using relative and raw coverage), share sweep, TOST equivalence for hi and bn per byte, sampling model, per-transfer table |
