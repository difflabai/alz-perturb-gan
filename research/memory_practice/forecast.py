"""Generate cross-validated predictions using only held-out predictors at inference time."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from source import HERE, STUDIES, csv_file

CUTOFFS = {"event": (0.33, 0.25, 0.32, 0.34, 0.50), "app": (0.75, 0.65, 0.85)}
STEPS = (750, 1500, 3000)
SEEDS = (22, 251)


def low(values, study, threshold):
    return values <= threshold if study == "event" else values < threshold


def fractional_nearest(distances, k):
    boundary = np.partition(distances, k - 1)[k - 1]
    # Scores at equal distance on the measurement scale share the boundary.
    tied = np.isclose(distances, boundary, rtol=0, atol=1e-12)
    nearer = (distances < boundary) & ~tied
    return (nearer.astype(float) + tied * ((k - nearer.sum()) / tied.sum())) / k


def one_fold(study, fold, train, test):
    x = train.predictor.to_numpy()
    y = train.outcome.to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (intercept + slope * x)
    rows = []

    def record(
        person, method, values, *, weights=None, pred=None, step=0, seed="", mass=0
    ):
        values = np.clip(values, 0, 1)
        mu = np.average(values, weights=weights) if pred is None else pred
        for threshold in CUTOFFS[study]:
            rows.append(
                dict(
                    study=study,
                    fold=fold,
                    person=person,
                    method=method,
                    step=step,
                    seed=seed,
                    mass=mass,
                    threshold=threshold,
                    prediction=mu,
                    probability=np.average(
                        low(values, study, threshold), weights=weights
                    ),
                )
            )

    for person, value in test.itertuples(index=False):
        record(person, "fold_mean", y)
        record(
            person, "three_neighbors", y, weights=fractional_nearest(abs(x - value), 3)
        )
        point = intercept + slope * value
        record(person, "linear", point + residuals, pred=np.clip(point, 0, 1))

    for setting in ("primary", "challenger"):
        files = []
        for seed in SEEDS:
            path = HERE / "weights" / f"{study}-{fold}-{setting}-{seed}.npz"
            with np.load(path) as archive:
                np.testing.assert_array_equal(archive["train_ids"], train.person)
                assert (
                    archive["input_sha256"].item()
                    == hashlib.sha256(train.to_csv(index=False).encode()).hexdigest()
                )
                mean, sd = archive["mean"], archive["sd"]
                np.testing.assert_allclose(
                    mean, np.mean(np.column_stack((x, y)), axis=0)
                )
                np.testing.assert_allclose(sd, np.std(np.column_stack((x, y)), axis=0))
                files.append(
                    {s: archive[f"draws_{s}"].astype(float) * sd + mean for s in STEPS}
                )
        for step in STEPS:
            masses = (
                (0.05, 0.01, 0.10, 0.20)
                if setting == "primary" and step == 3000
                else (0.05,)
            )
            for mass in masses:
                for person, value in test.itertuples(index=False):
                    samples = []
                    for seed, draws in zip(SEEDS, files):
                        pairs = draws[step]
                        k = round(len(pairs) * mass)
                        nearest = np.argsort(abs(pairs[:, 0] - value), kind="stable")[
                            :k
                        ]
                        samples.append(pairs[nearest, 1])
                        record(
                            person,
                            setting,
                            samples[-1],
                            step=step,
                            seed=str(seed),
                            mass=mass,
                        )
                    record(
                        person,
                        setting,
                        np.concatenate(samples),
                        step=step,
                        seed="both",
                        mass=mass,
                    )
    return rows


def forecast():
    rows = []
    for study in STUDIES:
        data = pd.read_csv(HERE / f"{study}.csv")
        for fold in range(5):
            test = (data.person - 1) % 5 == fold
            rows.extend(
                one_fold(
                    study,
                    fold,
                    data.loc[~test, ["person", "predictor", "outcome"]],
                    data.loc[test, ["person", "predictor"]],
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    csv_file(forecast(), "predictions.csv", p.parse_args().write)
