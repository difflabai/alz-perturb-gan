"""Quantify coverage of real predictors by the generated joint distribution."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from forecast import SEEDS, STEPS
from source import HERE, STUDIES, csv_file


def diagnostics():
    rows = []
    for study in STUDIES:
        people = pd.read_csv(HERE / f"{study}.csv")
        for fold in range(5):
            test = people[(people.person - 1) % 5 == fold]
            for setting in ("primary", "challenger"):
                for seed in SEEDS:
                    with np.load(
                        HERE / "weights" / f"{study}-{fold}-{setting}-{seed}.npz"
                    ) as saved:
                        assert set(test.person).isdisjoint(saved["train_ids"])
                        train = people[people.person.isin(saved["train_ids"])]
                        for step in STEPS:
                            pairs = (
                                saved[f"draws_{step}"].astype(float) * saved["sd"]
                                + saved["mean"]
                            )
                            x, y = pairs.T
                            lower, upper = np.quantile(x, [0.025, 0.975])
                            rows.append(
                                dict(
                                    study=study,
                                    fold=fold,
                                    setting=setting,
                                    seed=seed,
                                    step=step,
                                    test_n=len(test),
                                    inside_predictor_95=test.predictor.between(
                                        lower, upper
                                    ).sum(),
                                    predictor_sd_ratio=x.std()
                                    / train.predictor.std(ddof=0),
                                    outcome_sd_ratio=y.std()
                                    / train.outcome.std(ddof=0),
                                    generated_spearman=spearmanr(x, y).statistic,
                                    train_spearman=spearmanr(
                                        train.predictor, train.outcome
                                    ).statistic,
                                )
                            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    csv_file(diagnostics(), "support.csv", p.parse_args().write)
