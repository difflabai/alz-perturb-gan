"""Forecast both trial arms using only design information and historical controls."""

import argparse
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "risk_readout"))
from calibrate import read, table

METHODS = ("anchor", "no_effect", "empirical", "primary", "challenger")


def historical_level(row, horizon):
    value = float(row["control_numerator"]) / float(row["denominator"])
    if value <= 0 or horizon <= 0:
        raise ValueError("The historical comparator and time horizon must be positive")
    return value * horizon / float(row["horizon"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    source = read(HERE / "historical.csv")
    programs = {r["program"]: r for r in source}
    raw_effects = read(HERE.parent / "inputs/forecasts.csv")
    effects = {r["drug"]: r for r in raw_effects}
    if len(source) != len(programs) or set(programs) != set(effects) | {
        "external",
        "alternative",
    }:
        raise ValueError("Missing or duplicated historical study")
    records = []
    for target in read(HERE / "design.csv"):
        drug, trial, horizon = target["drug"], target["trial"], float(target["horizon"])
        same = historical_level(programs[drug], horizon)
        controls = {
            "same program": same,
            "other programs": median(
                historical_level(programs[d], horizon) for d in effects if d != drug
            ),
            "external": historical_level(programs["external"], horizon),
        }
        if trial == "CLARITY AD":
            strata = read(HERE / "clinical_stage.csv")
            mci = sum(
                int(r["randomized"]) * float(r["percent_mci"]) / 100 for r in strata
            ) / sum(int(r["randomized"]) for r in strata)
            controls["population sensitivity"] = (
                mci * historical_level(programs["alternative"], horizon)
                + (1 - mci) * controls["external"]
            )
        for background, control in controls.items():
            for method in METHODS:
                effect = float(effects[drug][method])
                additive = effect * horizon / 78
                fraction = additive / same
                rules = [
                    ("additive", additive, None),
                    ("proportional", control * fraction, fraction),
                ]
                for rule, benefit, fraction in rules:
                    records.append(
                        [
                            drug,
                            trial,
                            background,
                            method,
                            rule,
                            f"{control:.12g}",
                            f"{control - benefit:.12g}",
                            f"{benefit:.12g}",
                            f"{fraction:.12g}" if fraction is not None else "",
                        ]
                    )
    table(
        HERE / "forecasts.csv",
        [
            "drug",
            "trial",
            "background",
            "effect",
            "scale",
            "control",
            "active",
            "benefit",
            "proportion_averted",
        ],
        records,
        args.write,
    )


if __name__ == "__main__":
    main()
