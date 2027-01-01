"""Write Addendum F's paper numbers to results/numbers/numbers_exposure.json (CPU only).

    python analysis/exposure_numbers.py

Reads results/derived/exposure_endpoints.json (analysis/exposure_endpoints.py) and the data-preparation receipt in
results/audit/acl/exposure/.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import AUDIT, output, upstream  # noqa: E402

RECEIPT_DIR = AUDIT / "acl/exposure"


def numbers(ep):
    prep = json.loads(sorted(RECEIPT_DIR.glob("prep-receipt-*.json"))[-1].read_text())["receipt"]
    n = {"N_tokens": prep["N"], "hi_latn_fresh_docs": prep["fresh"]["hi_latn"]["docs"],
         "en_fresh_docs": prep["fresh"]["en"]["docs"], "seeds_complete": ep["seeds_complete"],
         "status": ep["status"]}
    if not ep["seeds_complete"]:
        return n
    n["primary"] = ep["primary"]
    n["multiples"] = ep.get("multiples")
    n["delta_multiples"] = ep.get("delta_multiples")
    n["erosion_mbpb"] = ep["erosion_mbpb"]
    n["S1"], n["S2"], n["S3"] = ep["S1_absolute"], ep["S2_rare_coverage"], ep["S3_specificity"]
    n["manipulation"] = {l: ep["manipulation_check_pre_tail"][l]["P_minus_C_mbpb"]
                         for l in ep["manipulation_check_pre_tail"]}
    n["levels_bpb"] = ep["levels_bpb"]
    n["seed_multiples"] = ep["seed_multiples"]
    n["historical_native_h100"] = ep.get("historical_native_h100")
    return n


def main():
    ep = json.loads(upstream("derived/exposure_endpoints.json").read_text())
    n = numbers(ep)
    output("numbers/numbers_exposure.json").write_text(json.dumps(n, indent=2) + "\n")


if __name__ == "__main__":
    main()
