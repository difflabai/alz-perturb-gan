"""Transport an index trial's effect using only the later placebo frequency."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent


def index_effect(d):
    if d["measure"] == "person":
        a, n, c, m = (
            d[key]
            for key in ("active_events", "active_n", "control_events", "control_n")
        )
        if not (
            0 < a < n
            and 0 < c < m
            and 0 < d["target_control_events"] < d["target_control_n"]
        ):
            raise ValueError("Invalid binomial inputs")
        active, control = a / n, c / m
        target = d["target_control_events"] / d["target_control_n"]
        effect = d["direction"] * np.log(active / control)
        se = np.sqrt(1 / a - 1 / n + 1 / c - 1 / m)
    elif d["measure"] == "recurrent":
        active, control, target = (
            d[key] for key in ("active_rate", "control_rate", "target_control_rate")
        )
        effect = d["direction"] * np.log(d["index_ratio"])
        se = np.log(d["index_high"] / d["index_low"]) / (2 * norm.ppf(0.975))
    else:
        raise ValueError("Unknown endpoint")
    return active, control, target, effect, se


def forecast(d, distributions):
    active, control, target, index, se = index_effect(d)
    upper = 1.0 if d["measure"] == "person" else np.inf
    direction = d["direction"]
    if direction not in (-1, 1) or not np.isfinite(se) or se <= 0:
        raise ValueError("Invalid effect precision or orientation")
    q = distributions["quantile"].to_numpy()
    if not np.allclose(q, (np.arange(1000) + 0.5) / 1000):
        raise ValueError("Unexpected frozen quantile grid")
    rows = []
    for baseline_factor in (0.75, 1.0, 1.25):
        baseline = min(target * baseline_factor, upper)
        for precision_factor in (0.5, 1.0, 2.0):
            scale = se * np.hypot(1, precision_factor)
            reference = {
                "no_effect": baseline,
                "absolute": baseline + active - control,
                "relative": baseline * np.exp(direction * index),
                "half_log": baseline * np.exp(direction * index / 2),
            }
            for method in (
                "unchanged",
                "empirical",
                "predictive_t",
                "primary",
                "challenger",
            ):
                # Interpolate on the frozen discrepancy scale before transforming.
                # This preserves the unchanged model's exact zero median.
                discrepancy = np.interp([0.1, 0.5, 0.9], q, distributions[method])
                log_ratios = direction * (index + scale * discrepancy)
                reference[method] = baseline * np.exp(log_ratios)
            for method, frequencies in reference.items():
                treated = np.clip(frequencies, 0, upper)
                benefit = d["scale"] * direction * (treated - baseline)
                if np.ndim(benefit):
                    low, mid, high = np.sort(benefit)
                else:
                    low, mid, high = np.nan, float(benefit), np.nan
                rows.append(
                    {
                        "baseline_factor": baseline_factor,
                        "baseline": baseline,
                        "target_to_index_se": precision_factor,
                        "method": method,
                        "median_benefit": mid,
                        "lower80": low,
                        "upper80": high,
                        "predicted_active": baseline + direction * mid / d["scale"],
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    design = json.loads((ROOT / "design.json").read_text())
    grids = pd.read_csv(ROOT.parent / "confirmation_drift/distributions.csv")
    forecast(design, grids).to_csv(
        ROOT / "forecasts.csv", index=False, float_format="%.12g"
    )
