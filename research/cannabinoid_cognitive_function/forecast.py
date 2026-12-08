"""Make out-of-fold week-26 forecasts using only other participants' outcomes."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from sources import HERE, table

STEPS = (750, 1500, 3000)


def maintained(vals):
    return np.all(vals >= 0, axis=1)


def predict(write):
    rows = []
    for fold in range(3):
        src = HERE / f"train_{fold}.csv"
        train = pd.read_csv(src)
        test = pd.read_csv(HERE / f"inputs_{fold}.csv")
        assert set(train.key).isdisjoint(test.key)
        samples = {}
        for name in ("primary", "challenger"):
            for seed in (22, 251):
                with np.load(HERE / "weights" / f"fold{fold}-{name}-{seed}.npz") as f:
                    assert (
                        str(f["source_sha256"])
                        == hashlib.sha256(src.read_bytes()).hexdigest()
                    )
                    for step in STEPS:
                        samples[name, seed, step] = (
                            f[f"standard_draws_{step}"].astype(float) * f["sd"]
                            + f["mean"]
                        )
        for r in test.itertuples():
            source = train[train.arm == r.arm].dropna(subset=["late_adas", "late_dsrs"])
            base = maintained(source[["late_adas", "late_dsrs"]].to_numpy()).mean()
            paired = source.dropna(subset=["early_mmse"])
            nearest = base
            if pd.notna(r.early_mmse) and len(paired) >= 3:
                k = max(3, int(np.ceil(len(paired) / 4)))
                distances = abs(paired.early_mmse - r.early_mmse)
                selected = paired[distances <= np.sort(distances)[k - 1]]
                nearest = maintained(
                    selected[["late_adas", "late_dsrs"]].to_numpy()
                ).mean()
            observed = (
                float(min(r.early_adas, r.early_dsrs) >= 0)
                if pd.notna(r.early_adas) and pd.notna(r.early_dsrs)
                else base
            )
            probs = {
                ("arm_prevalence", 0): base,
                ("nearest_measured", 0): nearest,
                ("early_joint_status", 0): observed,
            }
            for name in ("primary", "challenger"):
                for step in STEPS:
                    probabilities = []
                    for seed in (22, 251):
                        a = samples[name, seed, step][r.arm]
                        if pd.notna(r.early_mmse):
                            ix = np.argsort(abs(a[:, 0] - r.early_mmse), kind="stable")[
                                : len(a) // 4
                            ]
                            a = a[ix]
                        probabilities.append(maintained(a[:, 1:]).mean())
                    probs[name, step] = np.mean(probabilities)
            rows.extend(
                (r.key, fold, r.arm, method, step, value)
                for (method, step), value in probs.items()
            )
    table(
        pd.DataFrame(
            rows,
            columns=["key", "fold", "arm", "method", "updates", "prob_maintenance"],
        ),
        "forecasts.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    predict(p.parse_args().write)
