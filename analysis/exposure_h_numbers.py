"""Write Addendum H's paper numbers to results/numbers/numbers_exposure_h.json (CPU only).

    python analysis/exposure_h_numbers.py

Reads results/derived/exposure_h_endpoints.json (analysis/exposure_h_endpoints.py, which embeds F's registered
script for the pooled replication) and the data-preparation receipt in results/audit/acl/exposure_h/.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import AUDIT, output, upstream  # noqa: E402

RECEIPTS = AUDIT / "acl/exposure_h"


def numbers(ep, prep):
    f = ep["F_registered_script"]
    return {
        "addendum": "H",
        "N_tokens": prep.get("N"),
        "fresh_docs": {l: prep["fresh"][l].get("docs") for l in prep.get("fresh", {})},
        "f_pools_identical": prep.get("f_pools_identical"),
        "complete_cells": ep["complete_cells"], "missing": ep["missing"],
        "primary_D_seed0": ep["primary"],
        "H_S1_abs_hi_seed0": ep.get("H_S1_abs_hi"),
        "H_S2_D_seed1_pooled": ep.get("H_S2_D_seed1_pooled"),
        "replication_seed1": ep.get("H_R_replication_seed1"),
        "F_pooled_seeds": f.get("seeds_complete"),
        "F_pooled_primary": f.get("primary"), "F_pooled_S1": f.get("S1_absolute"),
        "F_pooled_S2": f.get("S2_rare_coverage"), "F_pooled_S3": f.get("S3_specificity"),
        "F_pooled_multiples": f.get("multiples"),
        "F_pooled_erosion_mbpb": {c: v["pooled"] for c, v in f.get("erosion_mbpb", {}).items()},
        "erosion_mbpb": ep.get("erosion_mbpb"), "multiples": ep.get("multiples"),
        "manipulation_check_pre_tail_P_minus_C_mbpb": ep.get("manipulation_check_pre_tail_P_minus_C_mbpb"),
        "C_seed0_vs_seed1": ep.get("C_seed0_vs_seed1"),
        "g0_rare_coverage_rho": ep.get("g0_rare_coverage_rho"),
        "exploratory_P_sw": ep.get("exploratory_P_sw"),
        "identity": ep.get("identity"),
    }


def main():
    ep = json.loads(upstream("derived/exposure_h_endpoints.json").read_text())
    prep = sorted(RECEIPTS.glob("prep-receipt-*.json"))
    prep = json.loads(prep[-1].read_text())["receipt"] if prep else {}
    output("numbers/numbers_exposure_h.json").write_text(json.dumps(numbers(ep, prep), indent=2) + "\n")


if __name__ == "__main__":
    main()
