"""Score control-arm response probabilities in the separate intervention arms."""

import csv
from pathlib import Path

import numpy as np
from cohort import CONTROL

from model import FORMULATION, run
from records import development, participants

ROOT = Path(__file__).resolve().parent


def write_rows(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = participants()
    _, y, groups, cut = development(data)
    actual = y >= 0
    probs = {
        "pooled": np.repeat(actual.mean(), 2),
        "stratified": np.array([actual[groups == i].mean() for i in range(2)]),
    }
    for variant in FORMULATION["variants"]:
        probs[variant] = np.mean(
            [run(data, variant, s, replay=True) for s in FORMULATION["seeds"]], axis=0
        )
    rules = [
        {
            "method": name,
            "baseline_split": f"{cut:.5f}",
            "at_or_below": f"{pr[0]:.7f}",
            "above": f"{pr[1]:.7f}",
        }
        for name, pr in probs.items()
    ]
    scores = []
    for arm, group in data[data.arm != CONTROL].groupby("arm"):
        test = group.dropna(subset=["baseline", "margin"])
        stratum = (test.baseline.to_numpy() > cut).astype(int)
        observed = (test.margin.to_numpy() >= 0).astype(float)
        for name, pr in probs.items():
            pred = pr[stratum]
            scores.append(
                {
                    "arm": arm,
                    "method": name,
                    "scored": len(test),
                    "observed_rate": f"{observed.mean():.7f}",
                    "predicted_rate": f"{pred.mean():.7f}",
                    "brier": f"{np.mean((pred - observed) ** 2):.7f}",
                }
            )
    write_rows("rules.csv", rules)
    write_rows("scores.csv", scores)


if __name__ == "__main__":
    main()
