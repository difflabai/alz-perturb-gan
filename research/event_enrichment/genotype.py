"""Standardize Study 201 risks to the Clarity APOE mix and assess subgroup error."""

import argparse

import numpy as np
import pandas as pd
from evaluate import ARMS, ROOT, contrast, save
from scipy.stats import binomtest


def indexed(name):
    data = pd.read_csv(ROOT / name).set_index(["arm", "copies"])
    index = pd.MultiIndex.from_product([ARMS, [0, 1, 2]], names=["arm", "copies"])
    if not data.index.is_unique or set(data.index) != set(index):
        raise ValueError("Expected all six arm and genotype groups")
    return data.reindex(index)


def freeze():
    source = indexed("genotype_source.csv")
    mix = indexed("genotype_mix.csv").total
    if (mix <= 0).any() or ((source.events < 0) | (source.events > source.total)).any():
        raise ValueError("Invalid genotype counts")
    rows = []
    for arm in ARMS:
        weights = mix.loc[arm].to_numpy() / mix.loc[arm].sum()
        e, n = source.loc[arm].events.to_numpy(), source.loc[arm].total.to_numpy()
        risks = e / n
        bounds = np.array(
            [
                binomtest(int(y), int(m)).proportion_ci(method="wilson")
                for y, m in zip(e, n)
            ]
        )
        est = weights @ risks
        rows.append(
            {
                "arm": arm,
                "source_crude": e.sum() / n.sum(),
                "standardized": est,
                "lower95": est - np.linalg.norm(weights * (risks - bounds[:, 0])),
                "upper95": est + np.linalg.norm(weights * (bounds[:, 1] - risks)),
            }
        )
    save("standardized", rows)


def score():
    counts = indexed("genotype_target.csv")
    if not counts.total.equals(indexed("genotype_mix.csv").total):
        raise ValueError("Evaluation denominators differ from the frozen target mix")
    rows = []
    for trial, table in [
        ("source", indexed("genotype_source.csv")),
        ("target", counts),
    ]:
        for group in range(3):
            g = table.xs(group, level="copies").loc[list(ARMS)]
            contrast(rows, g.events.to_numpy(), g.total.to_numpy(), trial)
            rows[-1]["copies"] = group
    save("genotype_contrasts", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["freeze", "score"])
    (freeze if cli.parse_args().stage == "freeze" else score)()
