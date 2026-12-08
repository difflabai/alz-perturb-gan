"""Compare the same allocation policies across all three held ID blocks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_offers import potentials
from measure import outcomes
from offer import BASE, PRIMARY
from wheld_data import directory, save


def frozen_blocks(cache):
    d = outcomes(cache)
    # Preserve the assigned-resident denominator when requiring the published
    # completer profile, since conditioning directly on a later visit can select arms.
    d["documented_with_fast"] = d.documented & d.FAST_1.notna()
    targets = [
        "documented",
        "documented_with_fast",
        "q_observed",
        "both_gains",
        "gain3",
        "less_agitated",
        "stage_stable_or_better",
    ]
    homes = d.groupby(["block", "home", "arm"])[targets].mean().reset_index()
    homes["n"] = d.groupby(["block", "home", "arm"]).size().to_numpy()
    predictions = []
    for block in [1, 2, 3]:
        f = pd.read_csv(directory(block) / "home_offers.csv").pivot(
            index="home", columns="method", values="offer"
        )
        held = homes[homes.block == block].set_index("home").loc[f.index]
        train = homes[homes.block != block]
        assert len(held) == (19 if block == 3 else 24)
        mean = train.groupby("arm")[targets].mean()
        means = (
            pd.read_csv(directory(block) / "development_rates.csv")
            .set_index("arm")
            .mean_home_rate
        )
        np.testing.assert_allclose(means, mean.documented)
        for endpoint in targets:
            g = held[["block", "arm", "n"]].copy()
            g["endpoint"] = endpoint
            g["y"] = held[endpoint]
            g["mu0"], g["mu1"] = potentials(
                held.arm, held[endpoint], mean.loc[0, endpoint], mean.loc[1, endpoint]
            )
            predictions.append(g.join(f[BASE + [PRIMARY]]))
    return pd.concat(predictions)


def evaluate(cache, write):
    df = frozen_blocks(cache)
    rows = []
    for outcome, data in df.groupby("endpoint", sort=False):
        for scope, g in [
            ("all", data),
            *((str(k), v) for k, v in data.groupby("block")),
        ]:
            g = g.reset_index()
            rng = np.random.default_rng(3808)
            by = g.groupby(["block", "arm"]).indices.values()
            boot = np.column_stack(
                [rng.choice(i, (4000, len(i)), replace=True) for i in by]
            )
            effect = (g.mu1 - g.mu0).to_numpy()
            for method in [*BASE, PRIMARY]:
                w = g[method].to_numpy()
                match = np.where(g.arm == 1, w, 1 - w)
                for ref in ["lottery", "moderate_severe"]:
                    v = g[ref].to_numpy()
                    delta = w - v
                    contrast = delta * effect
                    lo, hi = np.quantile(contrast[boot].mean(axis=1), [0.025, 0.975])
                    refmatch = np.where(g.arm == 1, v, 1 - v)
                    rows.append(
                        {
                            "test_block": scope,
                            "homes": len(g),
                            "endpoint": outcome,
                            "method": method,
                            "reference": ref,
                            "offers": w.sum(),
                            "centered_rate": (g.mu0 + w * effect).mean(),
                            "difference": contrast.mean(),
                            "lower": lo,
                            "upper": hi,
                            "resident_weighted": np.average(contrast, weights=g.n),
                            "normalized_ipw": np.average(g.y, weights=match)
                            - np.average(g.y, weights=refmatch),
                            "selected_wheld": w @ g.arm,
                            "selected_usual": w @ (1 - g.arm),
                        }
                    )
    save(pd.DataFrame(rows), "block_comparisons.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.write)
