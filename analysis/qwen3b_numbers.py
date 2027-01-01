"""Write Addendum J's paper numbers to results/numbers/numbers_qwen3b.json (CPU only).

    python analysis/qwen3b_numbers.py

Reads results/derived/qwen3b_endpoints.json (analysis/qwen3b_endpoints.py) and the frozen memory plan
(results/audit/acl/acl-qwen3b-v1.plan.json).

Qwen2.5-3B is under the Qwen Research License (non-commercial research and evaluation only). The released J files
are per-document losses and summaries; no weights, samples or other derivatives of the model are released.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import AUDIT, output, upstream  # noqa: E402
from collapse import qwen3b as J  # noqa: E402

PLAN = AUDIT / "acl/acl-qwen3b-v1.plan.json"


def numbers(d, plan):
    seeds = d["complete_seeds"]
    pooled = d["native"]["rows"]["pooled"] if "native" in d and "rows" in d["native"] else None
    jc = d.get("secondary", {}).get("jointly_complete", {})
    sw_ = d.get("sensitivity", {}).get("shared_window", {})
    return {"J": {
        "status": d["status"], "label": d.get("primary", {}).get("label"), "complete_seeds": seeds,
        "single_seed": d.get("single_seed"), "primary_checks": d.get("primary", {}).get("checks"),
        "pooled_multiple_gen1": pooled["multiple"] if pooled else None,
        "pooled_erosion_mbpb_gen1": pooled["erosion_mbpb"] if pooled else None,
        "english_draws_nonpositive": pooled["english_draws_nonpositive"] if pooled else None,
        "multiple_differences": pooled["multiple_differences"] if pooled else None,
        "seed_rows": {k: v for k, v in d["native"]["rows"].items() if k != "pooled"} if pooled else None,
        "ordering": d.get("secondary", {}).get("ordering"),
        "jointly_complete": {k: jc.get(k) for k in ("status", "tail_counts", "checks")}
        | {"pooled_multiple": jc["rows"]["pooled"]["multiple"] if "rows" in jc else None},
        "shared_window": {k: sw_.get(k) for k in ("status", "tail_counts", "checks")}
        | {"pooled_multiple": sw_["rows"]["pooled"]["multiple"] if "rows" in sw_ else None,
           "english_draws_nonpositive": sw_.get("rows", {}).get("pooled", {}).get("english_draws_nonpositive")},
        "exploratory_size_trend": d.get("exploratory_size_trend"),
        "descriptive": d.get("descriptive"),
        "memory_plan": plan,
        "license": J.LICENSE, "model": {"id": "Qwen/Qwen2.5-3B", "revision": J.C.QWEN3B_REVISION,
                                        "parameters": J.N_PARAMS},
    }}


def main():
    d = json.loads(upstream("derived/qwen3b_endpoints.json").read_text())
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else None
    output("numbers/numbers_qwen3b.json").write_text(json.dumps(numbers(d, plan), indent=2) + "\n")


if __name__ == "__main__":
    main()
