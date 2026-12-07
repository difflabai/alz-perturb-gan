"""Check whether the added programme worked better for the lower baseline group."""

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table
from external_populations.evaluate import effect


def contrast(rows, size):
    cells = {}
    for lower in ("0", "1"):
        arms = [
            next(r for r in rows if r["lower"] == lower and r["arm"] == a)
            for a in ("active", "control")
        ]
        n, m = (int(r[size]) for r in arms)
        if not n or not m:
            raise ValueError("Unrepresented severity and treatment combination")
        e, f = (int(r["successes"]) for r in arms)
        missing_a, missing_c = (int(r[size]) - int(r["assessed"]) for r in arms)
        d = e / n - f / m
        lo, hi = effect(e, n, f, m)
        cells[lower] = (d, lo, hi, d - missing_c / m, d + missing_a / n)
    high, low = cells["0"], cells["1"]
    diff = low[0] - high[0]
    # MOVER with independent trial participants in the two baseline strata.
    lower = diff - math.hypot(low[0] - low[1], high[2] - high[0])
    upper = diff + math.hypot(low[2] - low[0], high[0] - high[1])
    return [low[0], high[0], diff, lower, upper, low[3] - high[4], low[4] - high[3]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    source = read(HERE / "source_cells.csv")
    target = read(HERE / "target_cells.csv")
    cohorts = [("source", "local", source, "participants")]
    for cutoff in sorted({r["cutoff_rule"] for r in target}):
        cohorts.append(
            (
                "target",
                cutoff,
                [r for r in target if r["cutoff_rule"] == cutoff],
                "randomized",
            )
        )
    output = []
    for trial, rule, rows, size in cohorts:
        values = contrast(rows, size)
        output.append([trial, rule, *[f"{v:.8f}" for v in values]])
    table(
        HERE / "interaction.csv",
        [
            "trial",
            "cutoff_rule",
            "benefit_lower",
            "benefit_higher",
            "lower_minus_higher",
            "low95",
            "high95",
            "missing_outcomes_min",
            "missing_outcomes_max",
        ],
        output,
        args.write,
    )


if __name__ == "__main__":
    main()
