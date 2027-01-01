"""CPU fixtures exercise Phase 2 estimands and partial-pull behavior."""
import json

import numpy as np
import pytest

from scripts import phase2_analyze as p
from collapse.mix import save_synth


def ev(sums=(4., 8., 12., 16.), n=(2, 4, 6, 8)):
    return {"doc_sum": list(sums), "doc_n": list(n), "tail": [True, True, False, False]}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=lambda v: v.item()))


def test_paired_erosion_levels_relative_and_stats():
    r = ev()
    a = ev((6, 12, 18, 24))
    x = p.paired_summary(a, r, r["doc_n"], [True]*4, n_boot=100)
    assert x["level"]["estimate"] == 3
    assert x["reference_level"]["estimate"] == 2
    assert x["erosion"] == {"estimate": 1., "ci95": [1., 1.]}
    assert x["relative_erosion"] == {"estimate": .5, "ci95": [.5, .5]}
    # Large document variation must cancel in a paired difference.
    r = ev((2, 400, 12, 1600))
    a = ev(tuple(np.asarray(r["doc_sum"])+np.asarray(r["doc_n"])))
    assert p.paired_summary(a, r, r["doc_n"], [True]*4, n_boot=100)["erosion"]["ci95"] == [1, 1]


def test_byte_char_conversion_and_intervention(tmp_path):
    n = np.array([2, 4, 6, 8])
    np.savez(tmp_path / "en.npz", n_targets=n, n_bytes=n*2, n_chars=n,
             n_words=n, ends_with_eos=np.ones(4, bool), full_len=n)
    x = p.language_metrics(ev((6, 12, 18, 24)), ev(), ev((5, 10, 15, 20)), tmp_path, "en", 50, 0)
    x = x["subsets"]["tail"]
    assert x["bits/byte"]["erosion"]["estimate"] == pytest.approx(.5/np.log(2))
    assert x["bits/character"]["vs_native_A"]["estimate"] == pytest.approx(.5/np.log(2))
    assert x["bits/byte"]["relative_erosion"]["estimate"] == .5


@pytest.mark.parametrize("mutation", ["counts", "tail", "nan", "shape"])
def test_pair_rejects_misalignment(mutation):
    a, r = ev(), ev()
    if mutation == "counts": a["doc_n"][0] = 3
    if mutation == "tail": a["tail"][0] = False
    if mutation == "nan": a["doc_sum"][0] = float("nan")
    if mutation == "shape": a["doc_sum"].pop()
    with pytest.raises(ValueError):
        p.paired_summary(a, r, r["doc_n"], [True]*4, n_boot=20)


def test_missing_counts_preserves_token_results(tmp_path):
    x = p.language_metrics(ev(), ev(), None, tmp_path, "en", 20, 0)
    assert x["subsets"]["tail"]["bits/byte"]["status"] == "pending"
    assert x["subsets"]["all"]["nats/token"]["erosion"]["estimate"] == 0
    assert x["subsets"]["all"]["nats/token"]["vs_native_A"]["status"] == "pending"


def test_exact_sampling_hazards_and_budget_trim(tmp_path):
    path = tmp_path / "synth_en.npz"
    # One natural EOS, one invented EOS, one natural doc whose EOS was budget-trimmed.
    docs = [(np.array([1, 7, 2]), 1), (np.array([1, 7, 7, 2]), 1), (np.array([1, 7]), 1)]
    save_synth(path, docs, capped=[False, True, False])
    x = p.sampling_arrays(path, close_capped=True, eos_ids=[2])
    assert x["mean_length"] == 2
    assert x["median_length"] == 2
    assert x["capped_fraction"] == pytest.approx(1/3)
    assert x["eos_rate"] == pytest.approx(2/3)
    assert x["as_trained_stop_hazard"] == pytest.approx(2/6)
    assert x["censoring_corrected_stop_hazard"] == pytest.approx(1/5)
    assert x["budget_censored_docs"] == 1
    # Open capped sample supplies no stop label or fake-token subtraction.
    save_synth(path, [(np.array([1, 7, 2]), 1), (np.array([1, 7, 7]), 1)], capped=[False, True])
    x = p.sampling_arrays(path, close_capped=False, eos_ids=[2])
    assert x["fake_eos_tokens"] == 0
    assert x["censoring_corrected_stop_hazard"] == x["as_trained_stop_hazard"] == .25


def test_sampling_legacy_and_summary(tmp_path):
    path = tmp_path / "legacy.npz"
    save_synth(path, [(np.array([1, 7, 2]), 1)])
    assert p.sampling_arrays(path, close_capped=True, eos_ids=[2])["capping"]["status"] == "pending"
    x = p.sampling_summary({"docs": 10, "loss_tokens": 100, "capped_docs": 4}, True)
    assert x["capped_fraction"] == .4
    assert x["median_length"] is None
    assert x["as_trained_stop_hazard_bounds"] == [.09, .1]
    assert x["censoring_corrected_stop_hazard_bounds"] == [5/97, 6/96]


def test_receipt_loading_and_conflicts(tmp_path):
    directory = tmp_path / "runs/volume/runs/example/gen0"
    rel = "runs/example/gen0/eval_positions.json"
    write(tmp_path / "runs/analysis/phase2/gate-launches/a.json", {"files": {rel: json.dumps({"en": ev()})}})
    inputs = p.Inputs(tmp_path)
    assert inputs.load(directory, "eval_positions.json") == {"en": ev()}
    write(directory / "eval_positions.json", {"en": ev((1, 2, 3, 4))})
    with pytest.raises(ValueError, match="conflicting"):
        inputs.load(directory, "eval_positions.json")


def position_ev(content=2., eos=3.):
    row = ev()
    n = np.asarray(row["doc_n"])
    counts = np.column_stack([np.minimum(n, 2), np.maximum(n-2, 0)])
    eos_counts = np.zeros_like(counts)
    for j, size in enumerate(n):
        eos_counts[j, 0 if size <= 2 else 1] = 1
    sums = (counts-eos_counts)*content+eos_counts*eos
    row["doc_sum"] = sums.sum(1).tolist()
    row["position_metrics"] = {"version": 1, "buckets": [[1, 2], [3, 8]], "eos_token_ids": [2],
                               "doc_bucket_n": counts.tolist(), "doc_bucket_sum": sums.tolist(),
                               "doc_bucket_eos_n": eos_counts.tolist(), "doc_bucket_eos_sum": (eos_counts*eos).tolist(),
                               "doc_content_n": (n-1).tolist(), "doc_content_sum": ((n-1)*content).tolist(),
                               "doc_eos_n": [1]*4, "doc_eos_sum": [eos]*4}
    return row


def test_position_eos_splits_and_additive_ci(tmp_path):
    r, a = position_ev(), position_ev(3, 5)
    x = p.position_contrast(a, r, tmp_path, "en", n_boot=80, seed=4)["subsets"]["all"]
    assert x["content"]["erosion_nats_per_target"] == 1
    assert x["eos"]["erosion_nats_per_target"] == 2
    assert x["h_stop_descriptive"]["eos_exceeds_content"] is True
    assert x["total"]["erosion_nats_per_target"] == pytest.approx(24/20)
    content = x["paired_ci"]["content"]["additive_contribution"]["nats/token"]["erosion"]["estimate"]
    eos = x["paired_ci"]["eos"]["additive_contribution"]["nats/token"]["erosion"]["estimate"]
    assert content+eos == pytest.approx(24/20)
    assert x["paired_ci"]["eos"]["conditional_nats_per_target"]["erosion"]["ci95"] == [2, 2]


def test_spearman_ties_and_curvature_id_join():
    assert p.spearman([1, 1, 2, 3], [2, 2, 4, 6]) == pytest.approx(1)
    assert p.spearman([1, 1, 1], [1, 2, 3]) is None
    r = ev()
    r["tail"] = [True]*4
    a = {**r, "doc_sum": (np.asarray(r["doc_sum"])+np.array(r["doc_n"])*np.arange(4)).tolist()}
    blob = {"parameter_subset": {"last_k_layers": 1}, "languages": {"en": {"documents": [
        {"doc_index": i, "target_count": r["doc_n"][i], "tail": True,
         "hessian": {"trace": i, "probe_count": 2}} for i in (3, 1, 0, 2)]}}}
    x = p.curvature_association(blob, a, r, "en", n_boot=30)
    assert x["spearman"] == pytest.approx(1)
    assert x["n"] == 4 and x["small_n"]
    assert not x["below_threshold"]
    blob["languages"]["en"]["documents"][0]["target_count"] = 99
    with pytest.raises(ValueError, match="do not match"):
        p.curvature_association(blob, a, r, "en", n_boot=30)


@pytest.mark.parametrize("h0,effect,curve,strict,joint", [
    (None, None, None, "pending", "pending"),
    (False, None, None, "kill", "kill"),
    (True, False, False, "kill", "kill"),
    (True, True, False, "kill", "continue_exploratory"),
    (True, False, True, "continue_exploratory", "continue_exploratory"),
    (True, True, None, "pending", "continue_exploratory"),
])
def test_kill_rule_and_original_joint_rule(h0, effect, curve, strict, joint):
    result = p.gate_decision(h0, effect, curve)
    assert result["verdict"] == strict
    assert result["original_plan_joint_verdict"] == joint
    assert result["exploratory"]


def test_monotone_share_fit():
    np.testing.assert_allclose(p.monotone_fit([3, 1, 2]), [2, 2, 2])
    fit = p.share_fit([.3, .02, .1, .05], [1., 4., 2., 3.])
    assert fit["best_monotone"] == "decreasing"
    assert fit["sse"]["decreasing"] == 0
    assert fit["sse"]["flat"] == 5
    assert fit["spearman"] == pytest.approx(-1)
    assert p.share_fit([.1, .3], [1, 2])["status"] == "pending"
    assert p.share_fit([.02, .05, .1], [2, 2, 2])["sse_improvement"] == 0


def test_regression_familiarity_and_rare_word_rate():
    n = np.repeat(10, 40)
    rare = np.tile([0, .1, .2, .3], 10)
    familiar = np.repeat(np.linspace(1, 3, 10), 4)
    tail = np.tile([True, False], 20).tolist()
    g0 = {"doc_n": n.tolist(), "doc_sum": (familiar*n*np.log(2)).tolist(), "tail": tail}
    r = {**g0, "doc_sum": (2*n).tolist()}
    y = .5+2*familiar+3*rare
    a = {**r, "doc_sum": (2*n+y*n*np.log(2)).tolist()}
    x = p.familiarity_regression(a, r, g0, {"n_bytes": n}, rare, n_boot=50)
    assert x["r_squared"] == pytest.approx(1)
    assert x["coefficients"]["gen0_bits_per_byte"]["estimate"] == pytest.approx(2)
    assert x["coefficients"]["rare_word_rate"]["estimate"] == pytest.approx(3)
    assert x["coefficients"]["intercept"]["estimate"] is None  # constant length is collinear
    assert x["rare_word_rate"]["status"] == "available"


def fixture_repo(tmp_path):
    n = np.array([2, 4, 6, 8])
    heldout = tmp_path / "runs/analysis/phase1/heldout"
    heldout.mkdir(parents=True)
    for lang in p.C.LANGS:
        np.savez(heldout / f"{lang}.npz", n_targets=n, n_bytes=n*2, n_chars=n,
                 n_words=n, ends_with_eos=np.ones(4, bool), full_len=n)
    series = {}
    for seed, erosion in ((0, .1), (1, .11)):
        series[f"apertus-0.5b|A|s{seed}"] = {"subsets": {"tail": {u: {"languages": {
            l: {"erosion": [0, erosion]} for l in p.C.LANGS}} for u in p.UNITS_USED}}}
    write(tmp_path / "runs/analysis/phase1/units.json", {"series": series})
    write(tmp_path / "runs/analysis/phase1/seed_audit.json", {"verdict": "independent but weaker than claimed"})
    for phase_name in ("p2gate-native-v1", "p2gate-capfix-v1", "p2gate-b1eta2-v1", "p2gate-b4eta2-fixed30m-v1",
                       "p2share-sw02-v1", "p2share-sw05-v1", "p2share-sw10-v1", "p2share-sw30-v1"):
        phase = p.C.PHASES[phase_name]
        for arm_name in phase.arms:
            arm = p.C.ARMS[arm_name]
            for g in (0, 1):
                d = p.gen_dir(tmp_path / "runs/volume", phase, arm, 0, g)
                delta = (.3-arm.shares["sw"]) if phase_name.startswith("p2share") else .2
                if arm.synthetic == "none" or g == 0:
                    delta = 0
                elif arm_name == "P2_CAP":
                    delta = .1
                row = ev(tuple(n*(2+delta)))
                write(d / "eval.json", {l: {**row, "belebele": {"acc": .3}} for l in p.C.LANGS})
                write(d / "train.json", {"train_cfg": {"lr": 3e-5}, "train": {"steps": 2,
                      "train_tokens": 200, "loss_curve": [2, 1], "lr_curve": [3e-5, 1e-5]}})
                write(d / "synth_stats.json", {l: {"distinct_1": .2, "script_fraction": float("nan")} for l in p.C.LANGS})
    return tmp_path


def test_integration_controls_share_band_missing_and_idempotence(tmp_path):
    repo = fixture_repo(tmp_path)
    result = p.build_analysis(repo, n_boot=20)
    assert len(result["cells"]) == 30  # 2 cells of the 1.5B seed-1 replicate (gen 1) + 20 gate/share cells + 4 native seed-band + 4 share-endpoint seed cells
    cap = result["cells"]["p2gate-capfix-v1|P2_CAP|s0"]["languages"]["sw"]["subsets"]["tail"]["nats/token"]
    assert cap["erosion"]["estimate"] == pytest.approx(.1)
    assert cap["vs_native_A"]["estimate"] == pytest.approx(-.1)
    assert result["intervention_seed_band"]["sw"]["P2_CAP"]["beyond_seed_band"]
    assert result["seed_band"]["languages"]["en"]["nats/token"]["band"] == pytest.approx(.01)
    assert result["cells"]["p2gate-q0g-v1|P2_Q0G|s0"]["languages"]["en"]["status"] == "pending"
    assert result["share_sweep"]["sw"]["nats/token"]["fit"]["best_monotone"] == "decreasing"
    assert result == p.build_analysis(repo, n_boot=20)
    report = p.markdown_report(result)
    assert "Belebele" in report and "distinct_1" in report and "pending" in report
    assert "relative" in report.lower()
    # Missing/corrupt arm does not prevent other arms from being reported.
    phase = p.C.PHASES["p2gate-capfix-v1"]
    target = p.gen_dir(repo / "runs/volume", phase, p.C.ARMS["P2_CAP"], 0, 1) / "eval.json"
    target.write_text("{partial pull")
    result = p.build_analysis(repo, n_boot=10)
    assert result["cells"]["p2gate-capfix-v1|P2_CAP|s0"]["languages"]["en"]["status"] == "pending"


def test_no_results_cli_and_figures(tmp_path):
    p.main(["--repo", str(tmp_path), "--n-boot", "10"])
    out = tmp_path / "runs/analysis/phase2"
    result = json.loads((out / "analysis.json").read_text())
    assert result["gate"]["verdict"] == "pending"
    assert len(result["figures"]) == 10
    for filename in result["figures"]:
        assert (out / filename).stat().st_size > 1000
    assert json.loads((out / "gate_verdict.json").read_text())["verdict"] == "pending"


def test_bootstrap_matches_manual_paired_draws():
    a, r = ev((8, 10, 22, 30)), ev()
    n = np.asarray(r["doc_n"])
    mask = np.array([True, True, False, True])
    result = p.paired_summary(a, r, n, mask, n_boot=120, seed=12)
    idx = np.flatnonzero(mask)
    draws = np.random.default_rng(12).choice(idx, size=(120, len(idx)), replace=True)
    aa, rr = np.asarray(a["doc_sum"]), np.asarray(r["doc_sum"])
    expected = (aa[draws].sum(1)-rr[draws].sum(1))/n[draws].sum(1)
    np.testing.assert_allclose(result["erosion"]["ci95"], np.percentile(expected, [2.5, 97.5]))
    rel = (aa[draws].sum(1)-rr[draws].sum(1))/rr[draws].sum(1)
    np.testing.assert_allclose(result["relative_erosion"]["ci95"], np.percentile(rel, [2.5, 97.5]))


def test_control_pending_keeps_available_arm_levels(tmp_path):
    result = p.language_metrics(ev(), None, ev(), tmp_path, "en", 30, 0)
    assert result["status"] == "partial"
    token = result["subsets"]["all"]["nats/token"]
    assert token["level"]["estimate"] == 2
    assert token["erosion"]["status"] == "pending"
    assert token["reference_level"]["status"] == "pending"
    assert token["vs_native_A"]["estimate"] == 0


def test_conflicting_receipts_are_pending_not_first_wins(tmp_path):
    rel = "runs/example/gen0/curvature_test.json"
    launches = tmp_path / "runs/analysis/phase2/gate-launches"
    write(launches / "a.json", {"files": {rel: json.dumps({"value": 1})}})
    write(launches / "b.json", {"files": {rel: json.dumps({"value": 2})}})
    inputs = p.Inputs(tmp_path)
    row = inputs.optional(tmp_path / "runs/volume/runs/example/gen0", "curvature_test.json")
    assert row["status"] == "pending" and "conflicting" in row["reason"]
    assert inputs.warnings


def test_h0_independent_gap_and_optimizer_pair(tmp_path):
    repo = fixture_repo(tmp_path)
    heldout = repo / "runs/analysis/phase1/heldout"
    a = {"en": ev((6, 12, 18, 24)), "sw": ev((8, 16, 24, 32))}
    r = {"en": ev(), "sw": ev()}
    gap = p.independent_language_gap(a, r, heldout, "sw", n_boot=50, seed=0)
    assert gap["estimate"] == pytest.approx(.5/np.log(2))
    assert gap["gap_present"]
    result = p.build_analysis(repo, n_boot=10)
    pair = result["intervention_seed_band"]["sw"]["P2_B4E2_minus_P2_B1E2"]["nats/token"]
    assert pair["estimate"] == pytest.approx(0)
    assert not pair["beyond_seed_band"]
    inputs = p.Inputs(repo)
    write(repo / "runs/analysis/phase1/seed_audit.json", {"verdict": "contaminated"})
    assert p.seed_band(inputs)["status"] == "pending"


def test_populated_figure_paths_and_strict_json(tmp_path):
    repo = fixture_repo(tmp_path)
    result = p.build_analysis(repo, n_boot=5)
    out = repo / "runs/analysis/phase2"
    out.mkdir(parents=True, exist_ok=True)
    paths = p.write_figures(result, out)
    assert len(paths) == 10
    assert all((out / name).stat().st_size > 1000 for name in paths)
    json.dumps(result, allow_nan=False)


def test_h0_nondetection_does_not_assert_equivalence(tmp_path):
    repo = fixture_repo(tmp_path)
    heldout = repo / "runs/analysis/phase1/heldout"
    a = {"en": ev((6, 12, 18, 24)), "sw": ev((6, 12, 18, 24))}
    r = {"en": ev(), "sw": ev()}
    gap = p.independent_language_gap(a, r, heldout, "sw", n_boot=20, seed=0)
    assert gap["ci_overlaps_zero"]
    assert gap["gap_present"] is None


def test_sampling_metadata_prefers_final_receipt_snapshot(tmp_path):
    directory = tmp_path / "runs/volume/runs/example/gen0"
    write(directory / "sample_stats.json", {"en": {"docs": 99, "loss_tokens": 990, "capped_docs": 90}})
    write(directory / "done.json", {"sample": {"en": {"docs": 10, "loss_tokens": 100, "capped_docs": 4}}})
    phase = p.C.PHASES["p2gate-native-v1"]
    row = p.sampling_cell(p.Inputs(tmp_path), directory, phase, "en")
    assert row["docs"] == 10
    assert row["capped_fraction"] == .4
    assert row["mean_length"] == 10
    assert row["sources"][-1] == "done.json"


def test_pooled_familiarity_language_fixed_effects(tmp_path):
    n = np.repeat(10, 40)
    familiar = np.tile(np.linspace(1, 3, 20), 2)
    a, r, g0 = {}, {}, {}
    for j, lang in enumerate(("en", "sw")):
        row = {"doc_n": n.tolist(), "tail": np.tile([False, True], 20).tolist()}
        g0[lang] = {**row, "doc_sum": (familiar*n*np.log(2)).tolist()}
        r[lang] = {**row, "doc_sum": (2*n).tolist()}
        a[lang] = {**row, "doc_sum": (2*n+(1+2*familiar+3*j)*n*np.log(2)).tolist()}
        np.savez(tmp_path / f"{lang}.npz", n_targets=n, n_bytes=n, n_chars=n,
                 n_words=n, ends_with_eos=np.ones(40, bool), full_len=n)
    x = p.pooled_familiarity(a, r, g0, tmp_path, n_boot=30, seed=0)
    assert x["status"] == "available"
    assert x["languages"] == ["en", "sw"]
    assert x["language_reference"] == "en"
    assert x["coefficients"]["language:sw"]["estimate"] == pytest.approx(3)
    assert x["coefficients"]["gen0_bits_per_byte"]["estimate"] == pytest.approx(2)
    assert "hi" in x["skipped"]
