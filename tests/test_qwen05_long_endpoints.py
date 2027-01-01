"""Addendum I's registered estimator on fabricated trajectories."""

import json
import sys
from pathlib import Path

import numpy as np

from collapse import config as C

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))


def _fabricate(tmp_path, seeds=(0, 1)):
    """G's real cells for generations 0-1; generations 2-5 linear in g: A_g = R1 + g (A1 - R1), R_g = R1."""
    g_run = REPO / "results/runs/acl-qwen05-v1/qwen2.5-0.5b"
    root = tmp_path / "runs"
    gb, ib = root / "acl-qwen05-v1/qwen2.5-0.5b", root / "acl-qwen05long-v1/qwen2.5-0.5b"
    for s in seeds:
        for cell in (f"gen0-default-s{s}", f"A-s{s}/gen1", f"R-s{s}/gen1"):
            (gb / cell).mkdir(parents=True)
            for f in ("eval.json", "done.json"):
                (gb / cell / f).symlink_to(g_run / cell / f)
        a1, r1 = (json.loads((g_run / f"{arm}-s{s}/gen1/eval.json").read_text()) for arm in ("A", "R"))
        for g in range(2, 6):
            a = json.loads(json.dumps(a1))
            for l in C.LANGS:
                for field in ("doc_sum", "shared_tail_sum"):
                    a[l][field] = [r + g * (x - r) for x, r in zip(a1[l][field], r1[l][field])]
            for arm, ev in (("A", a), ("R", r1)):
                d = ib / f"{arm}-s{s}/gen{g}"
                d.mkdir(parents=True)
                (d / "eval.json").write_text(json.dumps(ev))
                (d / "done.json").write_text("{}")
    return root


def test_endpoints_reduce_to_generation_1_on_linear_trajectories(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("i_end", REPO / "analysis/qwen05_long_endpoints.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    spec = importlib.util.spec_from_file_location("g_end", REPO / "analysis/qwen05_endpoints.py")
    GE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(GE)
    root = _fabricate(tmp_path)
    out = E.main(root)
    assert out["complete_seeds"] == [0, 1] and out["inventory"]["s2-A5"]["missing"]
    # G's estimator at generation 1 on the same seeds.
    _, _, gevals, _ = GE.inventory(REPO / "results/runs")
    samples, counts = GE.erosion_samples({k: v for k, v in gevals.items() if k[0] in (0, 1)}, [0, 1])
    g = GE.summarize(samples["native"], counts["native"])["rows"]["pooled"]
    for l in C.LANGS:
        mine, ref = out["native"]["pooled"]["multiple"][l], g["multiple"][l]
        assert abs(mine["estimate"] - ref["estimate"]) < 1e-9
        assert np.allclose(mine["ci"], ref["ci"], atol=1e-9)
        assert abs(out["native"]["pooled"]["slope"][l]["estimate"] - g["erosion_mbpb"][l]["estimate"]) < 1e-6
        for gen in "12345":
            assert abs(out["native"]["pooled"]["multiple_by_generation"][gen][l]["estimate"] - ref["estimate"]) < 1e-9
    assert out["status"] == "supported"  # G's gen-1 pattern meets the registered rule
    assert abs(out["native"]["pooled"]["gen1_share_of_gen5_gap"]["sw"]["estimate"] - 0.2) < 1e-9
    assert set(out["units"]) == {"bits/byte", "nats/token", "relative"} and not out["descriptive"]["chars_available"]
    assert out["secondary"]["jointly_complete"]["tail_counts"] == {"en": 75, "hi": 54, "bn": 23, "sw": 87,
                                                                    "hi_latn": 46}
    ap = out["descriptive"]["apertus05_five_generation"]["0.5B|s0"]["multiple"]
    assert abs(ap["sw"]["estimate"] - 2.26) < 0.006 and abs(ap["hi"]["estimate"] - 0.93) < 0.006  # Table 2
    # One complete seed: incomplete, reported descriptively.
    for f in (root / "acl-qwen05long-v1/qwen2.5-0.5b/R-s1/gen5").iterdir():
        f.unlink()
    one = E.main(root)
    assert one["complete_seeds"] == [0] and one["status"] == one["primary"]["status"] == "incomplete"


def test_missing_tree_is_incomplete(tmp_path):
    import qwen05_long_endpoints as E

    out = E.main(tmp_path)
    assert out["complete_seeds"] == [] and out["status"] == out["primary"]["status"] == "incomplete"
