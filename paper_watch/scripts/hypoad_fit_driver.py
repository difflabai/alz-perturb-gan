"""Score three HypoAD donor splits and print a JSON record including the scientific gates."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alztest.hypoad_readout import hypothesis_checks, prepare, run_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-gate", action="store_true",
                        help="exit 1 if any declared scientific gate fails")
    args = parser.parse_args()
    data = prepare()
    results = [run_once(seed=s, data=data) for s in (0, 1, 2)]
    checks = hypothesis_checks(results)
    print(json.dumps({"design": "hypoad-fit-controls-v1", "results": results,
                      "hypothesis_checks": checks, "passed": all(checks.values())}, allow_nan=False))
    return int(args.require_gate and not all(checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
