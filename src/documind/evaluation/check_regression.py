"""CI gate: exit 1 if any metric falls below its threshold. Usage: check_regression results.json thresholds.json"""

from __future__ import annotations

import json
import sys


def main() -> int:
    results = json.load(open(sys.argv[1]))["metrics"]
    thresholds = json.load(open(sys.argv[2]))
    failed = False
    for metric, minimum in thresholds.items():
        value = results.get(metric)
        ok = value is not None and value >= minimum
        print(f"{'PASS' if ok else 'FAIL'}  {metric}: {value} (min {minimum})")
        failed |= not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
