"""Write Addendum G's paper numbers to results/numbers/numbers_qwen05.json (CPU only).

    python analysis/qwen05_numbers.py

Reads results/derived/qwen05_endpoints.json (analysis/qwen05_endpoints.py).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import output, upstream  # noqa: E402

def numbers(d):
    pooled = d["native"]["rows"]["pooled"] if "native" in d and "rows" in d["native"] else None
    jc, sw = d["secondary"]["jointly_complete"], d["sensitivity"]["shared_window"]
    return {"G": {
        "status": d["status"], "complete_seeds": d["complete_seeds"], "primary_checks": d["primary"].get("checks"),
        "pooled_multiple_gen1": pooled["multiple"] if pooled else None,
        "pooled_erosion_mbpb_gen1": pooled["erosion_mbpb"] if pooled else None,
        "seed_rows": {k: v for k, v in d["native"]["rows"].items() if k != "pooled"} if pooled else None,
        "ordering": d["secondary"]["ordering"],
        "jointly_complete": {k: jc.get(k) for k in ("status", "tail_counts", "checks")}
        | {"pooled_multiple": jc["rows"]["pooled"]["multiple"] if "rows" in jc else None,
           "paired_apertus05": jc.get("paired_apertus05_comparison")},
        "shared_window": {k: sw.get(k) for k in ("status", "tail_counts", "checks")}
        | {"english_draws_nonpositive": sw.get("rows", {}).get("pooled", {}).get("english_draws_nonpositive")},
        "descriptive": d.get("descriptive"),
    }}


def main():
    d = json.loads(upstream("derived/qwen05_endpoints.json").read_text())
    output("numbers/numbers_qwen05.json").write_text(json.dumps(numbers(d), indent=2) + "\n")


if __name__ == "__main__":
    main()
