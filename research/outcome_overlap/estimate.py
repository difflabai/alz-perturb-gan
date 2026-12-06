"""Predict linked patient counts from released margins and a separate training half."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT.parent / "arm_specific_response"
sys.path.insert(0, str(TRAINING))
from forecast import ARMS, FORMULATION, single


def margins(half):
    rows = pd.read_csv(ROOT.parent / "paired_response" / f"development{half}.csv")
    summary = []
    for arm, g in rows.groupby("arm"):
        summary.append(
            {
                "arm": arm,
                "total": g.people.sum(),
                "first": g.loc[g["first"].eq("yes"), "people"].sum(),
                "second": g.loc[g.second.eq("yes"), "people"].sum(),
            }
        )
    pd.DataFrame(summary).to_csv(ROOT / f"margins{half}.csv", index=False)


def odds(cells):
    neither, second, first, both = np.asarray(cells) + 0.5
    return both * neither / (first * second)


def conditional(total, first, second, odds_ratio):
    possible = np.arange(max(0, first + second - total), min(first, second) + 1)
    if odds_ratio is None:
        return possible, np.full(len(possible), 1 / len(possible))
    weights = [
        math.log(math.comb(first, j))
        + math.log(math.comb(total - first, second - j))
        + j * math.log(odds_ratio)
        for j in possible
    ]
    return possible, softmax(weights)


def forecast(training_half):
    target = pd.read_csv(ROOT / f"margins{1 - training_half}.csv").set_index("arm")
    associations, forecasts = [], []
    for arm in ARMS:
        train = pd.read_csv(TRAINING / f"half{training_half}-{arm}.csv")
        index = pd.MultiIndex.from_product(
            [["no", "yes"], ["no", "yes"]], names=["first", "second"]
        )
        cells = train.set_index(index.names).people.reindex(index).to_numpy()
        estimates = {"independence": 1.0, "uniform": None, "empirical": odds(cells)}
        for variant in FORMULATION["variants"]:
            seed_rates = []
            for seed in FORMULATION["seeds"]:
                _, diagnostic = single(training_half, arm, variant, seed, True)
                counts = diagnostic["pattern_counts"]
                seed_rates.append(np.asarray(counts) / sum(counts))
                associations.append(
                    {
                        "arm": arm,
                        "variant": variant,
                        "seed": seed,
                        "people": int(cells.sum()),
                        "neither": counts[0],
                        "second_only": counts[1],
                        "first_only": counts[2],
                        "both": counts[3],
                    }
                )
            estimates[variant] = odds(cells.sum() * np.mean(seed_rates, axis=0))
        m = target.loc[arm]
        for name, ratio in estimates.items():
            support, probs = conditional(m.total, m["first"], m.second, ratio)
            for j, prob in zip(support, probs):
                forecasts.append(
                    {
                        "arm": arm,
                        "method": name,
                        "total": m.total,
                        "both": j,
                        "odds_ratio": ratio,
                        "probability": prob,
                    }
                )
    for name, rows in [("draws", associations), ("forecast", forecasts)]:
        pd.DataFrame(rows).to_csv(
            ROOT / f"{name}{training_half}.csv", index=False, float_format="%.16g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("margins", "forecast"))
    p.add_argument("half", type=int, choices=(0, 1))
    args = p.parse_args()
    {"margins": margins, "forecast": forecast}[args.stage](args.half)
