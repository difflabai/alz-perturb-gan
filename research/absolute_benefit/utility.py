"""Project randomized marginal outcomes onto explicit clinical priorities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from score import risk_difference

ROOT = Path(__file__).resolve().parent


def exact_interval(x, n, tail):
    return np.array(
        [
            beta.ppf(tail, x, n - x + 1) if x else 0.0,
            beta.isf(tail, x + 1, n - x) if x < n else 1.0,
        ]
    )


def outcomes(data):
    rows = []
    events = data["outcomes"]
    n, m = data["active_n"], data["control_n"]
    for event in events:
        a, c = event["active"], event["control"]
        diff = risk_difference(a, n, c, m)
        lo, hi = (
            exact_interval(a, n, 0.05 / (4 * len(events)))
            - exact_interval(c, m, 0.05 / (4 * len(events)))[::-1]
        )
        rows.append(
            {
                **event,
                "active_n": n,
                "control_n": m,
                "rd": diff[1],
                "lower95": diff[0],
                "upper95": diff[2],
                "simultaneous_lo": lo,
                "simultaneous_hi": hi,
            }
        )
    return pd.DataFrame(rows)


def clinical(data):
    events = outcomes(data)
    units = data["scale"]
    utility = []
    for scenario in data["preferences"]:
        weights = np.array(scenario["weights"]) * events.direction.to_numpy()
        # A linear mean utility needs marginal risks, even when outcomes co-occur.
        lower = np.where(weights >= 0, events.simultaneous_lo, events.simultaneous_hi)
        upper = np.where(weights >= 0, events.simultaneous_hi, events.simultaneous_lo)
        utility.append(
            {
                "scenario": scenario["name"],
                "net_per_unit": units * np.dot(weights, events.rd),
                "joint_lower95": units * np.dot(weights, lower),
                "joint_upper95": units * np.dot(weights, upper),
            }
        )
    bounds = []
    for arm in ("active", "control"):
        n = data[arm + "_n"]
        qualified = np.where(events.direction == 1, events[arm], n - events[arm])
        bounds.append(
            {
                "arm": arm,
                "n": n,
                "min_people": int(max(0, qualified.sum() - (len(events) - 1) * n)),
                "max_people": int(qualified.min()),
            }
        )
    return events, pd.DataFrame(utility), pd.DataFrame(bounds)


if __name__ == "__main__":
    data = json.loads((ROOT / "clinical_inputs.json").read_text())
    for frame, name in zip(
        clinical(data),
        ("clinical_effects.csv", "preferences.csv", "overlap.csv"),
        strict=True,
    ):
        frame.to_csv(ROOT / name, index=False, float_format="%.12g")
