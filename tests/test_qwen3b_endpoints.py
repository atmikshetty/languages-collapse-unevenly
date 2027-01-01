"""Addendum J's registered estimator, checked on Addendum E's released 1.5B evaluations."""

import json
import subprocess
import sys
from pathlib import Path

from collapse import config as C

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))


def test_endpoints_reproduce_addendum_e_generation_1(tmp_path):
    """Fed E's 1.5B gen-0/gen-1 evaluations in J's layout, J's estimator returns E's published gen-1 results."""
    e_run = REPO / "results/runs/acl-qwen-v1/qwen2.5-1.5b"
    j_run = tmp_path / C.QWEN3B_PHASE / "qwen2.5-3b"
    for s in (0, 1):
        for cell in (f"gen0-default-s{s}", f"A-s{s}/gen1", f"R-s{s}/gen1"):
            (j_run / cell).mkdir(parents=True)
            for f in ("eval.json", "done.json", "train.json"):
                (j_run / cell / f).symlink_to(e_run / cell / f)
    cmd = [sys.executable, str(REPO / "analysis/qwen3b_endpoints.py"), "--run-root", str(tmp_path)]
    j = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    e = json.loads((REPO / "results/audit/acl/qwen-retry-endpoints.json").read_text())
    assert j["complete_seeds"] == [0, 1] and not j["single_seed"] and j["inventory"]["A-s2/gen1"]["missing"]
    assert j["native"]["rows"]["pooled"]["multiple"] == e["generations"]["1"]["pooled"]["multiple"]
    assert (j["secondary"]["jointly_complete"]["rows"]["pooled"]["multiple"]
            == e["sensitivity"]["jointly_complete"]["generations"]["1"]["pooled"]["multiple"])
    assert j["status"] == "supported" and j["primary"]["label"] == "2 seeds"
    assert j["secondary"]["ordering"] == {k: "supported" for k in ("sw-hi", "sw-bn", "hi_latn-hi", "hi_latn-bn")}
    trend = j["exploratory_size_trend"]
    assert trend["published_crosscheck"] == {"0.5B_matches_addendum_G": True, "1.5B_matches_addendum_E": True}
    assert trend["3B"]["pooled"]["multiple"] == trend["1.5B"]["pooled"]["multiple"]  # same files fed in
    # One complete seed: a decision, labelled single-seed (registered difference from G).
    for f in (j_run / "R-s1/gen1").iterdir():
        f.unlink()
    one = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    assert one["complete_seeds"] == [0] and one["single_seed"] and one["primary"]["label"] == "single-seed"
    assert one["status"] in ("supported", "unmet", "indeterminate")
    assert one["native"]["rows"]["pooled"]["multiple"] == one["native"]["rows"]["s0"]["multiple"]
    for f in (j_run / "gen0-default-s0").iterdir():
        f.unlink()
    none = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    assert none["status"] == "incomplete"


def test_release_copy_is_j_as_reported(tmp_path):
    """J's seed-0 cells give J as reported (single-seed); Addendum K later added seed 1 to the same run directory."""
    import qwen3b_endpoints as E

    copy = E.j_cells(REPO / "results/runs", tmp_path)
    assert not list(copy.rglob("*-s1"))
    reported = json.loads(json.dumps(E.main(copy), allow_nan=False))
    released = json.loads((REPO / "results/derived/qwen3b_endpoints.json").read_text())
    assert reported == released and released["complete_seeds"] == [0] and released["single_seed"]
