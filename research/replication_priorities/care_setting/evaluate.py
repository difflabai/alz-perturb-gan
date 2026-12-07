"""Score CLARITY and Boston forecasts on the Washington University memory clinic."""

import argparse
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "risk_readout"))
from calibrate import read, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    forecasts = {}
    for row in read(ROOT.parent / "risk_readout/forecasts.csv"):
        if row["arm"] == "active":
            forecasts.setdefault(row["method"], {})[int(row["subgroup"][0])] = float(
                row["probability"]
            )
    boston = read(ROOT.parent / "external/clinic.csv")
    prior = {}
    for copy in range(3):
        cells = [r for r in boston if int(r["e4_copies"]) == copy]
        prior[copy] = sum(int(r["aria_e"]) for r in cells) / sum(
            int(r["patients"]) for r in cells
        )
    pooled = sum(int(r["aria_e"]) for r in boston) / sum(
        int(r["patients"]) for r in boston
    )
    forecasts["Boston subgroup"] = prior
    forecasts["Boston pooled"] = dict.fromkeys(prior, pooled)

    records = read(ROOT / "observed.csv")
    # Recreate binary loss contributions from counts; each monitored person contributes once.
    sample = []
    for r in records:
        n, e = int(r["monitored"]), int(r["aria_e"])
        if not 0 <= e <= n:
            raise ValueError("Invalid clinical counts")
        if r["e4_copies"] != "unknown":
            key = int(r["e4_copies"])
            sample.extend([(key, 1)] * e + [(key, 0)] * (n - e))
    reference = forecasts["source subgroup"]
    scores = []
    for name, p in forecasts.items():
        losses = [(p[g] - y) ** 2 for g, y in sample]
        differences = [
            loss - (reference[g] - y) ** 2
            for loss, (g, y) in zip(losses, sample, strict=True)
        ]
        delta = mean(differences)
        half = 1.96 * stdev(differences) / len(sample) ** 0.5
        scores.append(
            [
                name,
                len(sample),
                sum(y for _, y in sample),
                f"{sum(p[g] for g, _ in sample):.5f}",
                f"{mean(losses):.8f}",
                f"{delta:.8f}",
                f"{delta - half:.8f}",
                f"{delta + half:.8f}",
            ]
        )
    table(
        ROOT / "scores.csv",
        [
            "method",
            "known_genotypes",
            "observed",
            "expected",
            "brier",
            "brier_minus_clarity",
            "paired_low95",
            "paired_high95",
        ],
        scores,
        args.write,
    )


if __name__ == "__main__":
    main()
