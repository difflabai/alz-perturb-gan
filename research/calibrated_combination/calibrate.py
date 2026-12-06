"""Lock mixing weights using only the preceding trial's published forecasts and outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ("additive", "multiplicative odds")
COLS = [f"p{i}" for i in range(4)]


def calibrate():
    previous = ROOT.parent / "combination"
    original = pd.read_csv(previous / "frozen.csv").set_index(["source", "rule"])
    truth = pd.read_csv(previous / "both.csv").set_index(["first", "second"]).people
    index = pd.MultiIndex.from_product([["no", "yes"], ["no", "yes"]])
    people = truth.reindex(index).to_numpy()
    rows = []
    for method in METHODS:
        current = []
        empirical = original.loc[("empirical", method), COLS].to_numpy(dtype=float)
        learned = original.loc[("primary", method), COLS].to_numpy(dtype=float)
        for w in [0, 0.25, 0.5, 0.75, 1]:
            p = (1 - w) * empirical + w * learned
            loss = -np.average(np.log(np.maximum(1e-12, p)), weights=people)
            current.append({"rule": method, "model_weight": w, "prior_log_loss": loss})
        selected = min(current, key=lambda r: r["prior_log_loss"])
        rows.extend({**r, "selected": r is selected} for r in current)
    pd.DataFrame(rows).to_csv(
        ROOT / "calibration.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    calibrate()
