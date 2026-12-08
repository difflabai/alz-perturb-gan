"""Predict microglia-culture scores without using held-out outcome measurements."""

import argparse

import numpy as np
import pandas as pd

from source import FEATURES, HERE, KEYS, digest, save_table, source, training

GROUP = ["method", "setting", "seed", "step", "mass"]
STEPS = (750, 1500, 3000)


def nearest(points, queries, k):
    output = []
    for q in queries:
        distances = np.sum((points - q) ** 2, axis=1)
        edge = np.partition(distances, k - 1)[k - 1]
        tied = distances == edge
        before = distances < edge
        output.append((before + (k - before.sum()) * tied / tied.sum()) / k)
    return np.asarray(output)


def forecast():
    src = source()
    parts = []
    for fold in range(4):
        train = training(fold)
        test = src[src.fold == fold]
        x = train[FEATURES].to_numpy()
        z = test[FEATURES].to_numpy()
        y = train.target_score.to_numpy()
        m, s = x.mean(0), x.std(0)
        xz, zz = (x - m) / s, (z - m) / s
        assert set(train.chemical).isdisjoint(test.chemical)

        def record(values, method, setting="", seed="", step=0, mass=0, *, test=test):
            df = test[KEYS + ["fold", "cux2", "source_score"]].copy()
            df["method"], df["setting"], df["seed"] = method, setting, seed
            df["step"], df["mass"] = step, mass
            df["forecast"] = values
            parts.append(df)

        record(test.source_score, "direct")
        record(y.mean(), "mean")
        record(nearest(xz, zz, 3) @ y, "three_nearest")
        beta = np.linalg.solve(xz.T @ xz + np.eye(xz.shape[1]), xz.T @ (y - y.mean()))
        record(y.mean() + zz @ beta, "ridge")
        for setting in ("primary", "challenger"):
            seed_outputs = {}
            for seed in (22, 251):
                with np.load(HERE / "weights" / f"{fold}-{setting}-{seed}.npz") as a:
                    np.testing.assert_array_equal(a["chemicals"], train.chemical)
                    np.testing.assert_array_equal(a["dose_uM"], train.dose_uM)
                    assert a["input_sha256"].item() == digest(
                        train[KEYS + FEATURES + ["target_score"]]
                    )
                    np.testing.assert_allclose(a["mean"][:-1], m)
                    np.testing.assert_allclose(a["sd"][:-1], s)
                    for step in STEPS:
                        pair = a[f"draws_{step}"].astype(float)
                        masses = (
                            (0.05, 0.01, 0.20)
                            if setting == "primary" and step == 3000
                            else (0.05,)
                        )
                        for mass in masses:
                            wt = nearest(pair[:, :-1], zz, round(mass * len(pair)))
                            result = (wt @ pair[:, -1]) * a["sd"][-1] + a["mean"][-1]
                            seed_outputs[step, mass, seed] = result
                            record(
                                result, "particlegan", setting, str(seed), step, mass
                            )
            for step, mass in sorted({key[:2] for key in seed_outputs}):
                result = np.mean(
                    [seed_outputs[step, mass, seed] for seed in (22, 251)], axis=0
                )
                record(result, "particlegan", setting, "both", step, mass)
    return pd.concat(parts, ignore_index=True)


def rank(group, protect_cell_count=True):
    eligible = group[group.cux2 >= 0] if protect_cell_count else group
    ordered = eligible.sort_values(
        ["forecast", "dose_uM", "chemical"],
        ascending=[False, True, True],
        kind="stable",
    )
    return ordered.drop_duplicates("chemical").assign(
        rank=lambda df: np.arange(1, len(df) + 1)
    )


def queues(pred):
    parts = []
    for _, g in pred.groupby(GROUP, dropna=False):
        for check in (True, False):
            parts.append(rank(g, check).assign(require_cell_count=check))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    pred = forecast()
    save_table(pred, "forecasts.csv", a.write)
    save_table(queues(pred), "frozen_queues.csv", a.write)
