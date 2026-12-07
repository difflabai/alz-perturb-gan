"""Forecast each arm after the midpoint using early observations and pinned historical fits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def predictions():
    design = json.loads((HERE / "design.json").read_text())
    early = pd.read_csv(HERE / "early.csv")
    history = pd.read_csv(HERE / "historical.csv").set_index("arm")
    mid = design["horizon"] / 2
    if len(early) != 33 or not np.allclose(early.time, np.linspace(0, mid, 33)):
        raise ValueError("Unexpected early grid")
    t = np.linspace(mid, 2 * mid, 33)
    steps = (t - mid) / (mid / 8)
    fits = {
        setting: pd.concat(
            [
                pd.read_csv(HERE / f"{setting}_{seed}.csv").set_index("arm")
                for seed in (22, 251)
            ]
        )
        .groupby("arm")
        .median_increment.mean()
        for setting in ("primary", "challenger")
    }
    frames = []
    for arm in ("active", "control"):
        survival = early[arm].to_numpy()[::4]
        hazards = -np.log(survival)
        increments = np.diff(hazards)
        rate = increments.mean()
        old = history.loc[arm]
        old_hazard = -np.log(old.midpoint_survival)
        learned = (old.primary_seed22_increment + old.primary_seed251_increment) / 2
        observed = np.log(old.midpoint_survival / old.final_survival)
        rates = {
            "primary": fits["primary"][arm],
            "challenger": fits["challenger"][arm],
            "historical_primary": rate * 8 * max(0, learned) / old_hazard,
            "all_early": rate,
            "recent": increments[-4:].mean(),
            "zero": 0.0,
            "historical_observed": rate * observed / old_hazard,
        }
        curves = {
            name: survival[-1] * np.exp(-max(0, r) * steps) for name, r in rates.items()
        }
        positive = hazards > 0
        shape = 1.0
        if positive.sum() >= 2:
            shape = max(
                0,
                np.polyfit(
                    np.log(early.time.to_numpy()[::4][positive]),
                    np.log(hazards[positive]),
                    1,
                )[0],
            )
        curves["weibull"] = np.exp(-hazards[-1] * (t / mid) ** shape)
        for name, s in curves.items():
            if (
                not np.isfinite(s).all()
                or not np.isclose(s[0], survival[-1])
                or np.any(np.diff(s) > 1e-12)
            ):
                raise ValueError(f"Invalid forecast for {arm} and {name}")
            frames.append(
                pd.DataFrame({"method": name, "arm": arm, "time": t, "survival": s})
            )
    return pd.concat(frames, ignore_index=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    path = HERE / "forecasts.csv"
    data = predictions().to_csv(index=False, float_format="%.10f")
    if args.write:
        path.write_text(data)
    elif path.read_text() != data:
        raise ValueError("Early forecasts differ from frozen output")


if __name__ == "__main__":
    main()
