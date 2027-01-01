"""Addendum K's registered estimators, checked against their parents' published seed-0 numbers, the released K
outcome, and a tree without K's seeds."""

import json
import shutil
import sys
from pathlib import Path



REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results/runs"
sys.path.insert(0, str(REPO / "analysis"))


def test_k2_estimator_reproduces_h_seed0():
    import exposure_h_endpoints as HE
    import seeds_k_endpoints as E

    cells = [("P_hi", 0), ("C", 0), ("P_sw", 0), ("P_hiL", 0), ("P_hi", 1), ("C", 1), ("P_hiL", 1)]
    inv = HE.inventory(RUNS)
    assert all(HE.is_complete(inv, c, s) for c, s in cells)
    e, *_ = E.erosions(RUNS, cells)
    pub = json.loads((REPO / "results/derived/exposure_h_endpoints.json").read_text())
    d0 = E.d_sw(e, (0,))
    assert d0["status"] == "supported"
    assert d0["D_sw"]["estimate"] == -pub["exploratory_P_sw"]["R_P_sw_minus_R_P_hi"]["estimate"]
    assert [round(-x, 12) for x in reversed(d0["D_sw"]["ci"])] == \
        [round(x, 12) for x in pub["exploratory_P_sw"]["R_P_sw_minus_R_P_hi"]["ci"]]
    ch = E.sw_change(e, (0,))
    assert ch["difference_mbpb"] == pub["exploratory_P_sw"]["abs_sw_mbpb"] and ch["label"] == "reduction"
    assert round(ch["multiple"]["P_sw"]["estimate"], 2) == 2.02 and round(ch["multiple"]["C"]["estimate"], 2) == 3.25
    assert E.closer(e, set(cells), (0,))["closer_to_hi_latn_than_hi"] == \
        pub["exploratory_P_sw"]["closer_to_hi_latn_than_hi"]


def test_k1_estimator_on_a_duplicated_seed(tmp_path):
    """With seed 1 a copy of seed 0, K1-R and K1-P must equal J's published single-seed decision and row."""
    import seeds_k_endpoints as E

    src = RUNS / "acl-qwen3b-v1/qwen2.5-3b"
    dst = tmp_path / "acl-qwen3b-v1/qwen2.5-3b"
    for a, b in (("gen0-default-s0", "gen0-default-s1"), ("A-s0/gen1", "A-s1/gen1"), ("R-s0/gen1", "R-s1/gen1")):
        for cell in (a, b):
            (dst / cell).mkdir(parents=True, exist_ok=True)
            for f in ("eval.json", "done.json", "train.json"):
                shutil.copy(src / a / f, dst / cell / f)
        if a.startswith("gen0"):
            for cell in (a, b):
                shutil.copy(src / a / "vllm_finish.json", dst / cell / "vllm_finish.json")
    out = E.k1(tmp_path)
    pub = json.loads((REPO / "results/derived/qwen3b_endpoints.json").read_text())
    assert out["complete_seeds"] == [0, 1] and out["seed0_matches_published_J"]
    assert out["K1_R"]["status"] == out["K1_P"]["status"] == pub["primary"]["status"] == "supported"
    assert out["native_seed1"]["rows"]["s1"]["multiple"] == pub["native"]["rows"]["s0"]["multiple"]
    assert out["native_pooled"]["rows"]["pooled"]["multiple"] == pub["native"]["rows"]["s0"]["multiple"]


def test_without_k_seeds_both_primaries_are_incomplete(tmp_path):
    """On J's and H's cells as they reported them (no seed-1 K cells), K1 and K2 are incomplete, as registered."""
    import exposure_h_endpoints as HE
    import qwen3b_endpoints as JE
    import seeds_k_endpoints as E

    JE.j_cells(RUNS, tmp_path)
    HE.h_cells(RUNS, tmp_path)
    k1, k2 = E.k1(tmp_path), E.k2(tmp_path)
    assert k1["complete_seeds"] == [0] and k1["K1_P"]["status"] == k1["K1_R"]["status"] == "incomplete"
    assert k2["primary"] == {"status": "incomplete", "missing": ["P_sw-s1"]}


def test_released_outcome_matches_the_registration_record():
    """The released K analysis carries the outcomes reported for Addendum K, and both cross-checks hold."""
    ep = json.loads((REPO / "results/derived/seeds_k_endpoints.json").read_text())
    k1, k2 = ep["K1"], ep["K2"]
    assert k1["complete_seeds"] == [0, 1] and k1["seed0_matches_published_J"]
    assert k1["K1_P"]["status"] == "supported" and k1["K1_R"]["status"] == "supported"
    m = k1["native_pooled"]["rows"]["pooled"]["multiple"]
    assert (round(m["sw"]["estimate"], 1), round(m["hi_latn"]["estimate"], 1)) == (18.6, 19.0)
    assert k2["primary"]["status"] == "supported" and round(k2["primary"]["D_sw"]["estimate"], 3) == 0.161
    assert k2["K2_S1_pooled_D_sw"]["status"] == "supported"
    assert all(k2["matches_published_H"].values()) and len(k2["matches_published_H"]) == 4
