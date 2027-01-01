"""Where the analysis reads released results and writes regenerated numbers.

    COLLAPSE_RESULTS  released results directory (default: <repo>/results)
    COLLAPSE_OUT      output directory for regenerated numbers (default: COLLAPSE_RESULTS)

Inputs that the pipeline itself regenerates (derived/r120m.json, derived/seed1_large.json,
numbers/numbers_main.json) are read from COLLAPSE_OUT when present there, so a run into a
fresh output directory uses its own upstream outputs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("COLLAPSE_RESULTS", REPO / "results")).resolve()
OUT = Path(os.environ.get("COLLAPSE_OUT", RESULTS)).resolve()

RUNS = RESULTS / "runs"            # per-generation run records (eval.json, train.json, ...)
HELDOUT = RESULTS / "heldout"      # per-document held-out metadata (<lang>.npz)
AUDIT = RESULTS / "audit"          # Phase 1 and addendum audit outputs
DERIVED = RESULTS / "derived"      # intermediate paper numbers
NUMBERS = RESULTS / "numbers"      # final numbers files quoted by the paper

for p in (str(REPO / "src"), str(REPO), str(REPO / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)


def upstream(rel: str) -> Path:
    """An input that the pipeline regenerates: prefer the copy in OUT."""
    p = OUT / rel
    return p if p.exists() else RESULTS / rel


def output(rel: str) -> Path:
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
