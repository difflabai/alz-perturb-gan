"""Freeze arm-level joint-response forecasts from one training half."""

import argparse

import numpy as np
import pandas as pd

from model import ARMS, FORMULATION, ROOT, run


def smooth(events, total):
    return (events + 0.5) / (total + 1)


def freeze(half):
    train = pd.read_csv(ROOT / f"development{half}.csv")
    both = train[train["first"].eq("yes") & train["second"].eq("yes")]
    pooled = smooth(both.people.sum(), train.people.sum())
    seeds = {}
    diagnostics = []
    for variant in FORMULATION["variants"]:
        predictions = []
        for seed in FORMULATION["seeds"]:
            forecast, contrast = run(half, variant, seed, replay=True)
            predictions.append(forecast)
            diagnostics.append({"variant": variant, "seed": seed, **contrast})
        seeds[variant] = np.mean(predictions, axis=0)
    pd.DataFrame(diagnostics).to_csv(
        ROOT / f"conditioning{half}.csv", index=False, float_format="%.12f"
    )
    values = []
    for i, arm in enumerate(ARMS):
        rows = train.loc[train.arm.eq(arm)]
        n = rows.people.sum()
        first = smooth(rows.loc[rows["first"].eq("yes"), "people"].sum(), n)
        second = smooth(rows.loc[rows["second"].eq("yes"), "people"].sum(), n)
        values.append(
            dict(
                arm=arm,
                pooled_joint=pooled,
                arm_joint=smooth(both.loc[both.arm.eq(arm), "people"].sum(), n),
                independent=first * second,
                **{variant: probability[i] for variant, probability in seeds.items()},
            )
        )
    pd.DataFrame(values).to_csv(
        ROOT / f"forecast{half}.csv", index=False, float_format="%.12f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("half", type=int, choices=[0, 1])
    freeze(parser.parse_args().half)
