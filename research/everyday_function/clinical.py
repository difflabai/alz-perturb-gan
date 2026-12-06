"""Estimate randomized treatment contrasts, observed coverage and missing-score bounds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from trial_source import ACTIVE, CONTROL, HIGH, LOW, RANDOMIZED, participants

ROOT = Path(__file__).resolve().parent


def contrast(data, field, baseline=None):
    columns = ["arm", field] + ([baseline] if baseline else [])
    obs = data.loc[data.arm.isin([ACTIVE, CONTROL]), columns].dropna()
    matrix = [np.ones(len(obs)), obs.arm.eq(ACTIVE).astype(float)]
    if baseline:
        matrix.append(obs[baseline].to_numpy() - obs[baseline].mean())
    x = np.column_stack(matrix)
    y = obs[field].to_numpy(dtype=float)
    pinv = np.linalg.pinv(x)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Trial design matrix is not identifiable")
    beta = pinv @ y
    h = np.einsum("ij,ji->i", x, pinv)
    se = np.linalg.norm(pinv[1] * (y - x @ beta) / (1 - h))
    crit = t.ppf(0.975, len(obs) - x.shape[1])
    return {
        "n": len(obs),
        "difference": float(beta[1]),
        "lower95": float(beta[1] - crit * se),
        "upper95": float(beta[1] + crit * se),
    }


def main():
    data = participants()
    arms = []
    bounds = {}
    for arm, n in RANDOMIZED.items():
        g = data.loc[data.arm == arm]
        outcomes = g.outcome.dropna()
        if not 0 < len(outcomes) <= len(g) <= n:
            raise ValueError("Unexpected group count")
        arm_row = {
            "arm": arm,
            "randomized": n,
            "public_records": len(g),
            "baseline_observed": int(g.baseline.count()),
            "final_observed": len(outcomes),
            "paired_primary": len(g.dropna(subset=["baseline", "outcome"])),
            "baseline_mean": g.baseline.mean(),
            "final_mean": outcomes.mean(),
            "secondary_observed": int(g.secondary.count()),
            "secondary_mean": g.secondary.mean(),
        }
        arms.append(arm_row)
        missing = n - len(outcomes)
        bounds[arm] = [(outcomes.sum() + missing * end) / n for end in (LOW, HIGH)]
    clinical = {
        "raw": contrast(data, "outcome"),
        "adjusted": contrast(data, "outcome", "baseline"),
        "full_sample_bounds": [
            bounds[ACTIVE][0] - bounds[CONTROL][1],
            bounds[ACTIVE][1] - bounds[CONTROL][0],
        ],
        "secondary": contrast(data, "secondary"),
    }
    if "walk_baseline" in data:
        calculated = data.assign(walk_change=data.secondary - data.walk_baseline)
        clinical["walk_change"] = contrast(calculated, "walk_change")
    if "rater_pair" in data:
        clinical["patient_minus_proxy"] = contrast(data, "rater_pair")
        for row in arms:
            subset = data.loc[data.arm == row["arm"], "rater_pair"].dropna()
            row["paired_raters"] = len(subset)
            row["patient_minus_proxy_mean"] = subset.mean()
    pd.DataFrame(arms).to_csv(ROOT / "arms.csv", index=False, float_format="%.10g")
    (ROOT / "clinical.json").write_text(
        json.dumps(clinical, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
