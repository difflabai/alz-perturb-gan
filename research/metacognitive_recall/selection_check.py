"""Stress-test the apparent value of targeting and report consistency within profiles."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import draws, stats
from recall_data import HERE, frame, table


def check(cache, write):
    data = frame(cache, ["pre", "six"])
    offers = pd.read_csv(HERE / "priorities.csv").set_index("participant")
    data = data.join(offers[["gan_3000", "gan_3000_gain"]])
    profiles = (
        data.groupby(["pre_correct", "pre_wrong"])
        .agg(
            people=("arm", "size"),
            offered=("gan_3000", "sum"),
            folds=("fold", "nunique"),
            min_predicted_gain=("gan_3000_gain", "min"),
            max_predicted_gain=("gan_3000_gain", "max"),
        )
        .reset_index()
    )
    table("baseline_profiles", profiles, write)
    pred = pd.read_csv(HERE / "forecasts.csv").pivot(
        index="participant", columns="candidate", values="regression"
    )
    d = data.dropna(subset=["six_net"]).copy()
    d["change"] = d.six_net - d.pre_net
    a = d.arm.to_numpy()
    select = d.gan_3000.to_numpy()
    assert np.isin(select, [0, 1]).all()
    selected = (
        d.groupby(["gan_3000", "arm"])
        .agg(
            observed=("arm", "size"),
            baseline=("pre_net", "mean"),
            at_six_months=("six_net", "mean"),
            change=("change", "mean"),
        )
        .reset_index()
    )
    table("selected_group_outcomes", selected, write)
    y = d.change.to_numpy()
    h = select - 1 / 3
    samples = draws(a)
    boot = np.hstack(samples)
    p = a.mean()
    ipw = h * (a / p - (1 - a) / (1 - p))
    # Centering and outcome regression reduce noise from unequal assignment in the selected subset.
    centered = ipw * (y - y.mean())
    m0 = pred.loc[d.index, 0].to_numpy() - d.pre_net.to_numpy()
    m1 = pred.loc[d.index, 1].to_numpy() - d.pre_net.to_numpy()
    aug = h * (m1 - m0 + a * (y - m1) / p - (1 - a) * (y - m0) / (1 - p))
    centered_boot = (ipw[boot] * (y[boot] - y[boot].mean(axis=1, keepdims=True))).mean(
        axis=1
    )
    rows = [
        ["frozen", *stats((ipw * y).mean(), (ipw * y)[boot].mean(axis=1))],
        ["common_change_centered", *stats(centered.mean(), centered_boot)],
        ["regression_augmented", *stats(aug.mean(), aug[boot].mean(axis=1))],
    ]
    # At offer fraction q, policy gain equals q(1-q) times the difference in subgroup effects.
    q = 1 / 3
    rng = np.random.default_rng(331022)
    interaction = 0.0
    simulated = np.zeros(10000)
    for chosen in (0, 1):
        for treatment in (0, 1):
            group = y[(select == chosen) & (a == treatment)]
            sign = 1 if treatment == chosen else -1
            interaction += sign * group.mean()
            simulated += sign * rng.choice(group, (10000, len(group))).mean(axis=1)
    rows.append(
        [
            "subgroup_standardized",
            *stats(q * (1 - q) * interaction, q * (1 - q) * simulated),
        ]
    )
    table(
        "selection_sensitivity",
        pd.DataFrame(rows, columns=["estimate", "gain_vs_random", "lo", "hi"]),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    check(args.cache, args.write)
