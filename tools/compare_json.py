"""Compare two JSON files: exact bytes, else numerically (relative tolerance), listing every difference.

    python tools/compare_json.py A.json B.json [--rtol 1e-12] [--ignore-key KEY ...]

Exit status 0 when the files agree (strings must match exactly unless their key is ignored).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def diff(a, b, path="", rtol=1e-12, ignore=()):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in ignore:
                continue
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'second' if k not in a else 'first'}")
            else:
                out += diff(a[k], b[k], f"{path}.{k}", rtol, ignore)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff(x, y, f"{path}[{i}]", rtol, ignore)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (a == b or (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=rtol, abs_tol=0.0)):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def compare(p: Path, q: Path, rtol=1e-12, ignore=()):
    if p.read_bytes() == q.read_bytes():
        return "identical", []
    a = json.loads(p.read_text(), parse_constant=float)
    b = json.loads(q.read_text(), parse_constant=float)
    d = diff(a, b, "", rtol, tuple(ignore))
    return ("numerically equal" if not d else "different"), d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first", type=Path)
    ap.add_argument("second", type=Path)
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--ignore-key", action="append", default=[])
    args = ap.parse_args()
    status, d = compare(args.first, args.second, args.rtol, args.ignore_key)
    print(f"{args.first.name}: {status}")
    for line in d[:50]:
        print("  ", line)
    if len(d) > 50:
        print(f"   ... {len(d) - 50} more")
    sys.exit(0 if status != "different" else 1)


if __name__ == "__main__":
    main()
