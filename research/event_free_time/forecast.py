"""Freeze randomized-arm projections using only the first half of follow-up."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    early = pd.read_csv(ROOT / "early_curve.csv")
    development = pd.read_csv(ROOT / "development.csv")
    formulation = json.loads(
        (ROOT.parent / "patient_outcomes/formulation.json").read_text()
    )
    cutoff = early.time.iloc[-1]
    time = np.linspace(cutoff, 2 * cutoff, 33)
    elapsed_bins = (time - cutoff) / (cutoff / 8)
    rows = []
    for arm in ("active", "control"):
        increments = development.loc[development.condition.eq(arm), "effect"].to_numpy()
        if increments.size != 8 or (increments < 0).any():
            raise ValueError("Expected eight nonnegative increments")
        levels = early[arm].iloc[4::4].to_numpy()
        anchor = levels[-1]
        hazards = -np.log(levels)
        positive = hazards > 0
        shape = max(
            0.0,
            np.polyfit(
                np.log(early.time.iloc[4::4][positive]), np.log(hazards[positive]), 1
            )[0],
        )
        predictions = {"weibull": np.exp(-hazards[-1] * (time / cutoff) ** shape)}
        rates = {
            "no_events": 0,
            "all_intervals": increments.mean(),
            "recent_four": increments[-4:].mean(),
        }
        for variant in formulation["variants"]:
            seed_medians = [
                json.loads((ROOT / "fits" / f"{variant}-{seed}.json").read_text())[
                    "forecast"
                ][arm]
                for seed in formulation["seeds"]
            ]
            rates[variant] = max(0, np.mean(seed_medians))
        for name, rate in rates.items():
            predictions[name] = anchor * np.exp(-rate * elapsed_bins)
        for method, pred in predictions.items():
            for t, value in zip(time, pred):
                rows.append((method, arm, t, value))
    pd.DataFrame(rows, columns=["method", "arm", "time", "survival"]).to_csv(
        ROOT / "forecasts.csv", index=False, float_format="%.12f"
    )


if __name__ == "__main__":
    main()
