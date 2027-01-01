"""Registered Addendum F analysis on a fake run tree built from committed historical native evaluations."""

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "results/runs"
sys.path.insert(0, str(ROOT / "analysis"))


def _tree(tmp, p_src, c_src):
    """p_src / c_src: (phase, seed) of historical cells standing in for each condition's seed 0."""
    from collapse import config as C

    train = C.PHASES["acl-exposure-p-v1"].train
    from dataclasses import asdict
    for cond, (phase, seed) in (("p", p_src), ("c", c_src)):
        name = f"acl-exposure-{cond}-v1"
        lang = C.EXPOSURE_PHASES[name]
        src = NATIVE / phase / "apertus-0.5b"
        dst = tmp / name / "apertus-0.5b"
        pre = dst / f"pre-{lang}-s0"
        for k, s in (("pre", f"gen0-default-s{seed}"), ("g0", f"gen0-default-s{seed}"),
                     ("A1", f"P2_A-s{seed}/gen1"), ("R1", f"P2_R-s{seed}/gen1")):
            d = {"pre": pre, "g0": dst / "gen0-default-s0", "A1": dst / "P2_A-s0/gen1", "R1": dst / "P2_R-s0/gen1"}[k]
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(src / s / "eval.json", d / "eval.json")
            if k == "pre":
                rec = {"seed": 0, "phase": name, "lang": lang, "tokens": 30_000_000, "train": {"steps": 228},
                       "train_cfg": asdict(train)}
            else:
                rec = {"phase": name, "seed": 0, "init": f"/vol/runs/{name}/apertus-0.5b/{pre.name}/ckpt",
                       "train_cfg": asdict(train), "tokens_per_gen": 30_000_000, "mix_counts": {"same": 1}}
            (d / "done.json").write_text(json.dumps(rec))
        st = {"hi_latn": {"rare_survival": 0.34 + (0.03 if cond == "p" else 0), "rare_survival_control": 0.5}}
        (dst / "gen0-default-s0" / "synth_stats.json").write_text(json.dumps(st))


@pytest.mark.skipif(not (NATIVE / "p2seed-native-v1").exists(), reason="historical evaluations not present")
def test_identical_conditions_are_unmet_and_seed1_is_incomplete(tmp_path):
    import exposure_endpoints as E

    _tree(tmp_path, ("p2gate-native-v1", 0), ("p2gate-native-v1", 0))
    out = E.main(tmp_path)
    assert out["seeds_complete"] == [0] and out["status"] == "complete-for-0"
    assert out["primary"]["difference"]["estimate"] == 0 and out["primary"]["status"] == "unmet"
    assert out["S1_absolute"]["status"] == "unmet"
    assert out["S2_rare_coverage"]["status"] == "supported"  # synthetic +0.06 in the fake stats
    assert out["S3_specificity"]["status"] in ("unmet", "indeterminate")
    assert out["manipulation_check_pre_tail"]["hi_latn"]["P_minus_C_mbpb"]["estimate"] == 0
    assert any(out["inventory"][k] for k in out["inventory"] if "-s1-" in k)


@pytest.mark.skipif(not (NATIVE / "p2seed-native-v1").exists(), reason="historical evaluations not present")
def test_different_seeds_give_a_determinate_contrast(tmp_path):
    import exposure_endpoints as E

    _tree(tmp_path, ("p2gate-native-v1", 0), ("p2seed-native-v1", 1))
    out = E.main(tmp_path)
    assert out["primary"]["status"] in ("supported", "unmet")
    lo, hi = out["primary"]["difference"]["ci"]
    assert lo <= hi and out["historical_native_h100"]["seeds"] == [0, 1, 2]


def test_missing_tree_is_incomplete(tmp_path):
    import exposure_endpoints as E

    out = E.main(tmp_path)
    assert out["status"] == "incomplete" and out["primary"]["status"] == "incomplete"


def test_release_copies_are_f_as_reported_and_the_pooled_replication(tmp_path):
    """F's seed-0 cells give F as reported; every released seed (Addendum H added seed 1) gives the pooled copy."""
    import exposure_endpoints as E

    released = ROOT / "results/derived"
    reported = json.loads(json.dumps(E.main(E.f_cells(NATIVE, tmp_path))))
    assert reported == json.loads((released / "exposure_endpoints.json").read_text())
    pooled = json.loads((released / "exposure_endpoints_s01.json").read_text())
    assert pooled["seeds_complete"] == [0, 1] and pooled["status"] == "complete"
    assert json.loads((released / "exposure_endpoints.json").read_text())["seeds_complete"] == [0]
