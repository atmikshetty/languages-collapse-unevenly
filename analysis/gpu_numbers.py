"""Write the Addendum D and E analyses to results/numbers/numbers_gpu.json.

    python analysis/gpu_numbers.py
"""
import json

from acl_endpoints import RUNS, family, matched
from _paths import output


def main():
    numbers = {"D": matched(RUNS), "E": family(RUNS)}
    output("numbers/numbers_gpu.json").write_text(json.dumps(numbers, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
