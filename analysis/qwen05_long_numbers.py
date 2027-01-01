"""Write Addendum I's paper numbers to results/numbers/numbers_qwen05_long.json (CPU only).

    python analysis/qwen05_long_numbers.py

Reads results/derived/qwen05_long_endpoints.json (analysis/qwen05_long_endpoints.py).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import output, upstream  # noqa: E402

def numbers(r):
    seeds = r["complete_seeds"]
    status = r["status"]
    if not seeds or "native" not in r:
        return {"addendum": "I", "status": status, "complete_seeds": seeds}
    p = r["native"]["pooled"]
    m, sl = p["multiple"], p["slope"]
    units = r["units"]
    marks = r["table2_marks"]
    share = p["gen1_share_of_gen5_gap"]
    ap = r["descriptive"]["apertus05_five_generation"]
    out = {
        "addendum": "I", "phase": r["phase"], "status": status, "complete_seeds": seeds,
        "primary": r["primary"],
        "per_byte_slope_mbpb_per_generation": {l: sl[l] for l in sl},
        "per_byte_slope_multiple": {l: m[l] for l in m},
        "multiple_differences": p["multiple_differences"],
        "english_slope_draws_nonpositive": p["english_slope_draws_nonpositive"],
        "seed_specific": {k: {"slope_mbpb": v["slope"], "multiple": v["multiple"]}
                          for k, v in r["native"].items() if k != "pooled"},
        "multiple_by_generation": p["multiple_by_generation"],
        "erosion_mbpb_by_generation": p["erosion_by_generation"],
        "gen1_share_of_gen5_gap": share,
        "step": p["step"],
        "other_units_pooled_multiple": {u: units[u]["pooled"]["multiple"] for u in units},
        "table2_marks": marks,
        "secondary": {k: {"status": v["status"], "checks": v.get("checks"), "tail_counts": v["tail_counts"],
                          "pooled_multiple": v["rows"]["pooled"]["multiple"] if "pooled" in v["rows"] else None}
                      for k, v in r["secondary"].items()},
        "apertus05_five_generation_per_byte": {k: v["multiple"] for k, v in ap.items()},
        "apertus05_five_generation_slope_mbpb": {k: v["slope_mbpb"] for k, v in ap.items()},
        "qwen05_minus_apertus05_pooled_slope_mbpb": r["descriptive"]["qwen05_minus_apertus05_pooled_slope_mbpb"],
        "R_max_shift_from_gen1_mbpb": r["descriptive"]["R_max_shift_from_gen1_mbpb"],
    }
    return out


def main():
    r = json.loads(upstream("derived/qwen05_long_endpoints.json").read_text())
    output("numbers/numbers_qwen05_long.json").write_text(json.dumps(numbers(r), indent=2) + "\n")


if __name__ == "__main__":
    main()
