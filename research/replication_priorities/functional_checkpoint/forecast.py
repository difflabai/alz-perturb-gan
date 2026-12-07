"""Freeze performance forecasts using only source trial counts and fits."""

import argparse
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table


def grouped(path):
    rows = read(path)
    result = {int(row["profile"]): row for row in rows}
    if len(rows) != 2 or set(result) != {0, 1}:
        raise ValueError("Expected two unique checkpoint groups")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    source = grouped(HERE / "development.csv")
    total = sum(int(r["n"]) for r in source.values())
    events = sum(int(r["events"]) for r in source.values())
    forecasts = {
        "source prevalence": [events / total] * 2,
        "carry forward": [0, 1],
        "source group rate": [
            (int(source[i]["events"]) + 0.5) / (int(source[i]["n"]) + 1) for i in (0, 1)
        ],
    }
    for variant in ("primary", "challenger"):
        fits = [grouped(HERE / f"{variant}_{seed}.csv") for seed in (22, 251)]
        forecasts["ParticleGAN " + variant] = [
            mean(float(f[i]["continuous"]) for f in fits) for i in (0, 1)
        ]
    rows = [
        [name, i, f"{p:.10f}"]
        for name, pair in forecasts.items()
        for i, p in enumerate(pair)
    ]
    table(
        HERE / "forecasts.csv", ["method", "profile", "probability"], rows, args.write
    )


if __name__ == "__main__":
    main()
