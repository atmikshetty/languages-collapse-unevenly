"""Write Addendum K's paper numbers to results/numbers/numbers_seeds_k.json (CPU only).

    python analysis/seeds_k_numbers.py

Reads results/derived/seeds_k_endpoints.json (analysis/seeds_k_endpoints.py).

Qwen2.5-3B is under the Qwen Research License (non-commercial research and evaluation only). K1's numbers are
summaries of per-document losses; no weights, samples or other derivatives of the model are released.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import output, upstream  # noqa: E402


def numbers(ep):
    k1, k2 = ep["K1"], ep["K2"]
    n = {"addendum": "K"}
    n["K1"] = {"complete_seeds": k1["complete_seeds"], "K1_P_pooled": k1.get("K1_P"), "K1_R_seed1": k1.get("K1_R")}
    if "native_pooled" in k1:
        rows = k1["native_pooled"]["rows"]
        n["K1"].update({
            "pooled": {k: rows["pooled"][k] for k in ("erosion_mbpb", "multiple", "multiple_differences",
                                                      "english_draws_nonpositive")},
            "seed1": {k: rows["s1"][k] for k in ("erosion_mbpb", "multiple", "multiple_differences",
                                                 "english_draws_nonpositive")},
            "seed0": {k: rows["s0"][k] for k in ("erosion_mbpb", "multiple")},
            "seed0_matches_published_J": k1["seed0_matches_published_J"],
            "secondary_pooled": {"S1_ordering": k1["secondary_pooled"]["S1_ordering"],
                                 "S2_jointly_complete": {"status": k1["secondary_pooled"]["S2_jointly_complete"]["status"],
                                                         "multiple": k1["secondary_pooled"]["S2_jointly_complete"]
                                                         ["rows"]["pooled"]["multiple"]},
                                 "shared_window": {"status": k1["secondary_pooled"]["shared_window"]["status"],
                                                   "multiple": k1["secondary_pooled"]["shared_window"]
                                                   ["rows"]["pooled"]["multiple"]}},
            "secondary_seed1": {"S1_ordering": k1["secondary_seed1"]["S1_ordering"],
                                "S2_status": k1["secondary_seed1"]["S2_jointly_complete"]["status"],
                                "shared_window_status": k1["secondary_seed1"]["shared_window"]["status"]},
            "descriptive": k1["descriptive"],
            "size_trend": {k: (v if not isinstance(v, dict) or "pooled" not in v else
                               {"seeds": v["seeds"], "multiple": v["pooled"]["multiple"],
                                "erosion_mbpb": v["pooled"]["erosion_mbpb"]})
                           for k, v in k1["size_trend"].items()}})
    n["K2"] = {k: k2.get(k) for k in ("complete_cells", "primary", "K2_S1_pooled_D_sw", "seed0_D_sw_seen",
                                       "K2_S2_S3_sw_change", "closer_to_hi_latn_than_hi", "P_sw_pooled",
                                       "manipulation_check_pre_tail_P_sw_minus_C_mbpb", "P_sw_s1_minus_s0_mbpb",
                                       "P_sw_s1_levels_bpb", "P_sw_s1_g0_rare_coverage_rho", "matches_published_H",
                                       "identity")}
    if "erosion_mbpb" in k2:
        n["K2"]["erosion_mbpb"] = {c: k2["erosion_mbpb"][c] for c in k2["erosion_mbpb"] if c.startswith("P_sw")}
        n["K2"]["multiples"] = {c: k2["multiples"][c] for c in k2["multiples"] if c.startswith("P_sw")}
    return n


def main():
    ep = json.loads(upstream("derived/seeds_k_endpoints.json").read_text())
    n = numbers(ep)
    output("numbers/numbers_seeds_k.json").write_text(json.dumps(n, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
