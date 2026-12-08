"""Check calendar support and the exploratory fixed-period forecasts."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from source import HERE, table


def evaluate(write):
    path = HERE / "source.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    tr = pd.read_csv(path).pivot(index="month", columns="arm", values="risk")
    target = (
        pd.read_csv(HERE / "reserved.csv")
        .pivot(index="month", columns="arm", values="risk")
        .loc[1:12, ["B", "D"]]
        .to_numpy()
    )
    h = -np.diff(np.log1p(-tr[["A", "C"]].to_numpy()), axis=0)
    rates = {("observed", "source", 0): h.reshape(2, 6, 2).mean(axis=1)}
    support = []
    for method in ["primary", "challenger"]:
        for step in [750, 1500, 3000]:
            for seed in [22, 251]:
                pred = np.empty((2, 2))
                for a, arm in enumerate(["A", "C"]):
                    with np.load(
                        HERE / "weights" / f"{arm}-{method}-{seed}.npz"
                    ) as state:
                        points = (
                            state[f"draws_{step}"].astype(float) * state["sd"]
                            + state["mean"]
                        )
                    time = points[:, 0]
                    support.append(
                        (
                            method,
                            step,
                            seed,
                            arm,
                            time.min(),
                            time.max(),
                            sum(time.min() <= m <= time.max() for m in range(1, 13)),
                            np.mean(points[:, 1] < 0),
                        )
                    )
                    for i, period in enumerate(["first", "second"]):
                        with np.load(
                            HERE / "weights" / f"{arm}-{period}-{method}-{seed}.npz"
                        ) as state:
                            assert (
                                str(state["input_sha256"]) == digest
                                and str(state["arm"]) == arm
                            )
                            vals = (
                                state[f"draws_{step}"].astype(float) * state["sd"]
                                + state["mean"]
                            )
                        assert vals.shape == (4096, 1)
                        pred[i, a] = np.maximum(0, vals).mean()
                rates[method, str(seed), step] = pred
            rates[method, "ensemble", step] = (
                rates[method, "22", step] + rates[method, "251", step]
            ) / 2
    rows = []
    forecasts = []
    for (method, seed, step), pair in rates.items():
        risks = -np.expm1(-np.cumsum(np.repeat(pair, 6, axis=0), axis=0))
        gap = risks[:, 0] - risks[:, 1]
        true = target[:, 0] - target[:, 1]
        rows.append(
            (
                method,
                seed,
                step,
                100 * abs(gap - true).mean(),
                100 * abs(risks - target).mean(),
                100 * gap[-1],
            )
        )
        forecasts.extend([(method, seed, step, m + 1, *risks[m]) for m in range(12)])
    table(
        pd.DataFrame(
            rows,
            columns=[
                "method",
                "seed",
                "updates",
                "gap_mae_points",
                "arm_mae_points",
                "month12_gap_points",
            ],
        ),
        "fixed_period_scores.csv",
        write,
    )
    table(
        pd.DataFrame(
            forecasts,
            columns=[
                "method",
                "seed",
                "updates",
                "month",
                "stop_risk",
                "continue_risk",
            ],
        ),
        "fixed_period_forecasts.csv",
        write,
    )
    table(
        pd.DataFrame(
            support,
            columns=[
                "method",
                "updates",
                "seed",
                "arm",
                "min_month",
                "max_month",
                "source_months_within_range",
                "negative_increment_fraction",
            ],
        ),
        "generated_support.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    evaluate(p.parse_args().write)
