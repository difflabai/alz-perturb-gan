"""Fit the frozen ALZ recipe to each nutrition trial arm separately."""

import argparse
import csv
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "treatment_timing"))
from forecast import design, risk_over_time, write

sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run


def single(role, variant, seed, *, replay):
    spec, _, _ = design(study=ROOT)
    arm = spec[role]
    with (ROOT / "source.csv").open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        (row,) = [r for r in reader if r["arm"] == arm]
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source.csv"
        with source.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)
        fitted = run(variant, seed, replay, source=source, folder=ROOT / "fits" / role)
    return fitted[row["subgroup"], arm]


def freeze():
    spec, _, counts = design(study=ROOT)
    seeds = []
    forecasts = []
    for variant in FORMULATION["variants"]:
        for role in ("active", "comparator"):
            arm = spec[role]
            risks = []
            for seed in FORMULATION["seeds"]:
                risk = single(role, variant, seed, replay=True)
                risks.append(risk)
                seeds.append(
                    {"variant": variant, "seed": seed, "arm": arm, "source_risk": risk}
                )
            k, n = counts[arm]
            for setting in spec["evaluations"]:
                same = setting["cohort"] == "same_cohort"
                ratio = setting["duration"] / spec["source_duration"] - int(same)
                p = risk_over_time(statistics.mean(risks), ratio)
                previous = k / n if same else 0
                forecasts.append(
                    {
                        "setting": setting["setting"],
                        "model": variant,
                        "arm": arm,
                        "interval_probability": p,
                        "cumulative_probability": previous + (1 - previous) * p,
                    }
                )
    write("arm_seed_risks.csv", seeds, study=ROOT)
    write("arm_forecasts.csv", forecasts, study=ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("role", choices=["active", "comparator"])
    fit.add_argument("variant", choices=FORMULATION["variants"])
    fit.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    commands.add_parser("freeze")
    args = parser.parse_args()
    if args.stage == "fit":
        single(args.role, args.variant, args.seed, replay=False)
    else:
        freeze()
