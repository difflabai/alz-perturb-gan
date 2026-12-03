"""Repeat the fixed shortlist evaluation on twenty alternate whole-family splits."""

import numpy as np
import pandas as pd
from train_model import (
    DRUG_SCREEN,
    HEADS,
    HERE,
    MODELS,
    assess,
    digest,
    fit_predict,
    panel_from,
    structure_groups,
)

CHECK_HASH = "014debafb2b1b0e0f428fc9773149cb672040b2a2d635302914662762af0e492"


def rebalance(groups, seed):
    sizes = np.bincount(groups)
    random_order = np.random.default_rng(seed).random(len(sizes))
    order = np.lexsort((random_order, -sizes))
    fold_size = np.zeros(5, dtype=int)
    assignments = np.empty(len(sizes), dtype=int)
    for family in order:
        fold = fold_size.argmin()
        assignments[family] = fold
        fold_size[fold] += sizes[family]
    return assignments[groups]


def main():
    if digest(HERE / "FOLD_CHECK.md") != CHECK_HASH:
        raise ValueError("Fold-check specification changed")
    assay = DRUG_SCREEN / "amyloid"
    panel, *_ = panel_from(assay / "primary.csv", assay / "identities.csv")
    x, sim, groups, _ = structure_groups(panel.parent.tolist())
    x = x.astype(float)
    y = panel[HEADS].to_numpy(dtype=float)
    rows = []
    for seed in range(20):
        folds = rebalance(groups, seed)
        expected = sum(10 * panel.loc[folds == f, "joint"].mean() for f in range(5))
        for model in MODELS:
            pred = np.empty_like(y)
            for f in range(5):
                test = folds == f
                pred[test] = fit_predict(
                    model, x[~test], y[~test], x[test], sim[np.ix_(test, ~test)]
                )
            for j, h in enumerate(HEADS):
                panel[f"{model}_{h}"] = pred[:, j]
            s = assess(panel, folds, groups, model, expected)
            joint = s["joint"]
            blind = s["amyloid_only"]
            rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "joint_hits": joint["joint_hits"],
                    "blind_joint_hits": blind["joint_hits"],
                    "joint_low_count": joint["survival_failures"],
                    "blind_low_count": blind["survival_failures"],
                    "distinct_hit_families": joint["distinct_hit_families"],
                    "distinct_hit_folds": sum(n > 0 for n in joint["fold_joint_hits"]),
                    "expected_hits": expected,
                    "random_tail": joint["random_tail_for_joint_hits"],
                    "passed": all(s["advance_checks"].values()),
                }
            )
    pd.DataFrame(rows).to_csv(HERE / "alternate_folds.csv", index=False)


if __name__ == "__main__":
    main()
