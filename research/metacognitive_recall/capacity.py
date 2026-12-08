"""Check how missing memory scores and fold-specific offsets affect 15-place decisions."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from recall_data import HERE, frame, table

sys.path.insert(0, str(HERE.parent / "exercise_memory"))
from forecast import allocation


def difference_bounds(data, delta):
    arm_limits = {}
    for arm, g in data.groupby("arm"):
        w = delta.loc[g.index]
        effect = w * (g.six_net - g.pre_net)
        ends = np.stack([w * (-8 - g.pre_net), w * (8 - g.pre_net)])
        lo = effect.fillna(pd.Series(ends.min(axis=0), index=g.index))
        hi = effect.fillna(pd.Series(ends.max(axis=0), index=g.index))
        arm_limits[arm] = (lo.mean(), hi.mean())
    return [arm_limits[1][0] - arm_limits[0][1], arm_limits[1][1] - arm_limits[0][0]]


def capacity(cache, write):
    df = frame(cache, ["pre", "six"])
    weights = pd.read_csv(HERE / "priorities.csv").set_index("participant")
    # Assign five places in each held fold as a sensitivity to between-fold offsets.
    for name in ["gan_3000", "regression", "arm_mean"]:
        scores = weights[name + "_gain"]
        weights[name + "_within_fold"] = scores.groupby(weights.fold).transform(
            lambda g: allocation(-g.to_numpy(), 5)
        )
    rows = []
    for name in [
        "mistakes",
        "regression",
        "gan_3000",
        "gan_fresh",
        "arm_mean_within_fold",
        "regression_within_fold",
        "gan_3000_within_fold",
    ]:
        w = weights[name]
        delta = w - 1 / 3
        observed = delta * (df.six_net - df.pre_net)
        by_arm = observed.groupby(df.arm).mean()
        rows.append(
            [
                name,
                w.sum(),
                np.abs(w - weights.gan_3000).sum() / 2,
                by_arm[1] - by_arm[0],
                *difference_bounds(df, delta),
            ]
        )
    table(
        "capacity_sensitivity",
        pd.DataFrame(
            rows,
            columns=[
                "method",
                "places",
                "places_differing_from_frozen_gan",
                "observed_gain_vs_random",
                "gain_lower_missing",
                "gain_upper_missing",
            ],
        ),
        write,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    capacity(args.cache, args.write)
