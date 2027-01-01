"""Write configs/*.json from src/collapse/config.py (the single source of truth).

    python tools/export_configs.py          # write
    python tools/export_configs.py --check  # exit 1 if configs/ is stale (used by the tests)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collapse import config as C  # noqa: E402

GROUPS = {
    "phase1": ["smoke", "pilot", "main-small", "main-small-s1", "main-large"],
    "phase2": [p for p in C.PHASES if p.startswith(("p2gate-", "p2seed-", "p2share-"))],
    "addendum_d": [C.MATCHED_REAL],
    "addendum_e": [C.QWEN_PHASE],
    "addendum_f": list(C.EXPOSURE_PHASES),
    "addendum_g": [C.QWEN05_PHASE],
    "addendum_h": list(C.EXPOSURE_H_PHASES),
    "addendum_i": [C.QWEN05LONG_PHASE],
    "addendum_j": [C.QWEN3B_PHASE],
}


def phase_record(name):
    p = C.PHASES[name]
    return {"name": p.name, "run_dir": p.run_name, "model": p.model, "model_id": C.MODEL_REGISTRY[p.model],
            "arms": {a: {**asdict(C.ARMS[a]), "shares_id": C.ARMS[a].shares_id} for a in p.arms},
            "seeds": list(p.seeds), "generations": p.generations, "tokens_per_gen": p.tokens_per_gen,
            "train": asdict(p.train), "sample": asdict(p.sample), "gen0_source": p.gen0_source}


def render():
    out = {"common.json": {
        "languages": list(C.LANGS),
        "sources": {l: asdict(s) for l, s in C.SOURCES.items()},
        "belebele": C.BELEBELE,
        "default_shares": C.DEFAULT_SHARES, "swap_shares": C.SWAP_SHARES,
        "models": C.MODEL_REGISTRY,
        "heldout_docs": C.HELDOUT_DOCS, "heldout_max_tokens": C.HELDOUT_MAX_TOKENS,
        "prefix_docs": C.PREFIX_DOCS, "max_generations": C.MAX_GENERATIONS,
        "max_tokens_per_gen": C.MAX_TOKENS_PER_GEN, "slice_headroom": C.SLICE_HEADROOM,
        "real_slice_tokens_legacy": {l: C.real_slice_tokens(l) for l in C.LANGS},
    }}
    covered = set()
    for group, names in GROUPS.items():
        out[f"{group}.json"] = {n: phase_record(n) for n in names}
        covered |= set(names)
    missing = set(C.PHASES) - covered
    assert not missing, f"phases without a config group: {sorted(missing)}"
    return {k: json.dumps(v, indent=2, sort_keys=False) + "\n" for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = render()
    stale = [k for k, v in files.items() if not (ROOT / "configs" / k).exists()
             or (ROOT / "configs" / k).read_text() != v]
    if args.check:
        if stale:
            sys.exit(f"configs/ out of date: {stale}; run python tools/export_configs.py")
        return
    for k, v in files.items():
        (ROOT / "configs" / k).write_text(v)
    print("wrote", sorted(files))


if __name__ == "__main__":
    main()
