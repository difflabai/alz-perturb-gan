"""Score the frozen forecasts using the reserved arms and later visits."""

import argparse

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from source import HERE, table


def observed():
    monthly = (
        pd.concat([pd.read_csv(HERE / f"{s}.csv") for s in ("source", "reserved")])
        .pivot(index="month", columns="arm", values="risk")
        .sort_index()
    )
    steps = pd.concat(
        [pd.read_csv(HERE / f"{s}_steps.csv") for s in ("source", "reserved")]
    ).sort_values(["arm", "month"])
    assert monthly.shape == (49, 4) and monthly.notna().all().all()
    return monthly, steps


def exact_area(steps, arm, end):
    part = steps[(steps.arm == arm) & (steps.month < end)]
    return np.diff(np.r_[part.month, end]) @ (1 - part.risk.to_numpy())


def score(write):
    monthly, steps = observed()
    pred = pd.read_csv(HERE / "predictions.csv", dtype={"seed": str})
    scores = []
    horizons = []
    areas = []
    for group, frame in pred.groupby(["method", "seed", "updates", "future"]):
        raw = frame.pivot(index="month", columns="action", values="risk")[
            ["stop", "continue"]
        ].to_numpy()
        for stratum, arms in [("memantine", ["B", "D"]), ("no_memantine", ["A", "C"])]:
            obs = monthly[arms].to_numpy()
            for anchor, start in [("baseline", 0), ("month12", 12)]:
                # Same participants remaining at risk at 12 months define this landmark;
                # no refill of earlier information in the frozen predictions.
                risk = 1 - (1 - raw) / (1 - raw[start]) * (1 - obs[start])
                times = np.arange(49)
                gap = risk[:, 0] - risk[:, 1]
                true = obs[:, 0] - obs[:, 1]
                for low, high, phase in [(1, 12, "year1"), (13, 48, "later")]:
                    if low <= start or (phase == "year1" and stratum == "no_memantine"):
                        continue
                    idx = (times >= low) & (times <= high)
                    scores.append(
                        (
                            *group,
                            stratum,
                            anchor,
                            phase,
                            np.abs(gap[idx] - true[idx]).mean() * 100,
                            np.abs(risk[idx] - obs[idx]).mean() * 100,
                        )
                    )
                for t in [12, 24, 36, 48]:
                    if t <= start or (stratum == "no_memantine" and t <= 12):
                        continue
                    horizons.append(
                        (
                            *group,
                            stratum,
                            anchor,
                            t,
                            100 * risk[t, 0],
                            100 * risk[t, 1],
                            100 * gap[t],
                            100 * true[t],
                            100 * (gap[t] - true[t]),
                            *[
                                int(gap[t] >= th) == int(true[t] >= th)
                                for th in [0.05, 0.10, 0.15]
                            ],
                        )
                    )
                    measured = np.array(
                        [
                            exact_area(steps, a, t) - exact_area(steps, a, start)
                            if start
                            else exact_area(steps, a, t)
                            for a in arms
                        ]
                    )
                    predicted = trapezoid(1 - risk[start : t + 1], axis=0)
                    coarse = trapezoid(1 - obs[start : t + 1], axis=0)
                    areas.append(
                        (
                            *group,
                            stratum,
                            anchor,
                            t,
                            *(predicted.tolist()),
                            *(measured.tolist()),
                            predicted[1] - predicted[0],
                            measured[1] - measured[0],
                            coarse[1] - coarse[0],
                        )
                    )
    base = ["method", "seed", "updates", "future", "stratum", "anchor"]
    table(
        pd.DataFrame(
            scores, columns=[*base, "period", "gap_mae_points", "arm_mae_points"]
        ),
        "scores.csv",
        write,
    )
    table(
        pd.DataFrame(
            horizons,
            columns=[
                *base,
                "month",
                "forecast_stop_pct",
                "forecast_continue_pct",
                "forecast_gap_points",
                "observed_gap_points",
                "error_points",
                "class_5_correct",
                "class_10_correct",
                "class_15_correct",
            ],
        ),
        "landmarks.csv",
        write,
    )
    table(
        pd.DataFrame(
            areas,
            columns=[
                *base,
                "month",
                "forecast_stop_months",
                "forecast_continue_months",
                "observed_stop_months",
                "observed_continue_months",
                "forecast_advantage_months",
                "observed_advantage_months",
                "observed_monthly_approximation",
            ],
        ),
        "placement_free.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    score(p.parse_args().write)
