"""collapse: recursive-training (model collapse) experiments across five language varieties.

Modules
-------
config       languages, data sources, arms, phases: the whole experiment definition
data         streams FineWeb-2 / FineWeb-Edu into held-out, prefix and sliced real pools; Belebele
mix          builds each arm's training documents per generation with exact loss-token budgets
train        continued pretraining (fp32 master weights, bf16 autocast, prefix-masked packing)
sample       vLLM prefix-conditioned sampling at temperature 1 with per-request seeds
evaluate     held-out, tail and head NLL; Belebele passage NLL and accuracy
textstats    pre-registered word, tail, rare-word, Zipf and script metrics of samples
chain        resumable generation loop for one (phase, arm, seed) cell
stats        ratio-of-sums erosion slopes with paired document bootstrap
curvature    Hutchinson curvature probes used in the exploratory curvature analysis
acl_snapshot    immutable file manifests that bind the follow-up studies to their inputs
acl_checkpoint  lossless checkpoint archives stored as a difference from the base model
exposure*       Addenda F and H: extra real text of one language before the protocol
qwen05*, qwen3b Addenda G, I and J: the protocol on Qwen2.5-0.5B (one and five generations) and 3B
"""
