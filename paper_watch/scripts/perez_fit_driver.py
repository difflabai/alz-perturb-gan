"""Score a donor-stratified BIN1 benchmark on either the 30 PCs or three cis genes."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alztest.data import perez_untreated_h5ad
from alztest.perez import CIS, passes_gate, read_cis, run_once


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--space", choices=("genome", "cis"), default="genome")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", type=Path)
    p.add_argument("--require-proven", action="store_true")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.steps < 1:
        p.error("seeds must be unique and steps positive")
    cis = read_cis(perez_untreated_h5ad()) if args.space == "cis" else None
    results = [run_once(seed, args.steps, cis=cis) for seed in args.seeds]
    for row in results:
        row["passed_seed_gate"] = passes_gate(row)
    protocol_run = set(args.seeds) == {0, 1, 2} and args.steps == 300
    proven = protocol_run and all(row["passed_seed_gate"] for row in results)
    record = {"space": args.space, "cis_genes": list(CIS) if cis is not None else [],
              "particlegan": version("particlegan"), "torch": version("torch"),
              "numpy": version("numpy"), "ed_estimator": "V", "shuffle_unit": "training donor", "results": results,
              "fixed_seeds_and_budget": protocol_run, "passed_scientific_gate": proven}
    report = json.dumps(record, allow_nan=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(report)
    print(report, end="")
    return int(args.require_proven and not proven)


if __name__ == "__main__":
    sys.exit(main())
