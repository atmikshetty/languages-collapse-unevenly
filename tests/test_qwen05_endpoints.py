"""Addendum G's registered estimator, checked on Addendum E's released 1.5B evaluations."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "analysis/qwen05_endpoints.py"


def _endpoints(run_root):
    return json.loads(subprocess.run([sys.executable, str(SCRIPT), "--run-root", str(run_root)],
                                     capture_output=True, text=True, check=True).stdout)


def test_endpoints_reproduce_addendum_e_generation_1(tmp_path):
    """Fed E's 1.5B gen-0/gen-1 evaluations in G's layout, G's estimator returns E's published gen-1 results."""
    from collapse import config as C

    e_run = ROOT / "results/runs/acl-qwen-v1/qwen2.5-1.5b"
    g_run = tmp_path / C.QWEN05_PHASE / "qwen2.5-0.5b"
    for s in (0, 1):
        for cell in (f"gen0-default-s{s}", f"A-s{s}/gen1", f"R-s{s}/gen1"):
            (g_run / cell).mkdir(parents=True)
            for f in ("eval.json", "done.json", "train.json"):
                (g_run / cell / f).symlink_to(e_run / cell / f)
    g = _endpoints(tmp_path)
    e = json.loads((ROOT / "results/audit/acl/qwen-retry-endpoints.json").read_text())
    assert g["complete_seeds"] == [0, 1] and g["inventory"]["A-s2/gen1"]["missing"]
    assert g["native"]["rows"]["pooled"]["multiple"] == e["generations"]["1"]["pooled"]["multiple"]
    assert (g["secondary"]["jointly_complete"]["rows"]["pooled"]["multiple"]
            == e["sensitivity"]["jointly_complete"]["generations"]["1"]["pooled"]["multiple"])
    assert g["status"] == "supported" and g["sensitivity"]["shared_window"]["status"] == "indeterminate"
    assert g["secondary"]["ordering"] == {k: "supported" for k in ("sw-hi", "sw-bn", "hi_latn-hi", "hi_latn-bn")}
    # One complete seed: descriptive only.
    for f in (g_run / "R-s1/gen1").iterdir():
        f.unlink()
    one = _endpoints(tmp_path)
    assert one["complete_seeds"] == [0] and one["status"] == one["primary"]["status"] == "incomplete"


def test_missing_tree_is_incomplete(tmp_path):
    out = _endpoints(tmp_path)
    assert out["complete_seeds"] == [] and out["status"] == out["primary"] == "incomplete"
