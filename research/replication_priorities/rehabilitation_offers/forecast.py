"""Freeze arm-specific forecasts and the associated incremental success probabilities."""

import argparse
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table


def indexed(path):
    raw = read(path)
    rows = {r["profile"]: r for r in raw}
    if len(raw) != 4 or rows.keys() != {
        f"{arm}_{low}" for arm in ("active", "control") for low in (0, 1)
    }:
        raise ValueError("Expected one forecast per randomized arm and severity group")
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    counts = indexed(HERE / "development.csv")
    predictions = {
        "source group rates": {
            k: (int(v["events"]) + 0.5) / (int(v["n"]) + 1) for k, v in counts.items()
        }
    }
    for v in ("primary", "challenger"):
        runs = [indexed(HERE / f"{v}_{s}.csv") for s in (22, 251)]
        predictions["ParticleGAN " + v] = {
            k: mean(float(run[k]["continuous"]) for run in runs) for k in counts
        }
    output = []
    for method, rows in predictions.items():
        for low in (0, 1):
            a, c = rows[f"active_{low}"], rows[f"control_{low}"]
            output.append([method, low, f"{a:.10f}", f"{c:.10f}", f"{a - c:.10f}"])
    table(
        HERE / "forecasts.csv",
        ["method", "lower", "active", "control", "additional_success"],
        output,
        args.write,
    )


if __name__ == "__main__":
    main()
