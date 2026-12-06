"""Use an earlier trial alone to forecast an independent statin trial."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.home_program.freeze import TRANSFER

Z = norm.ppf(0.975)


def oriented(row):
    """Return a benefit-oriented estimate and its approximate standard error."""
    if row.measure == "mean_difference_p":
        # Two-sided p for the contrast. Both the effect and p can be rounded.
        return row.estimate, abs(row.estimate) / norm.isf(row.p_value / 2)
    if row.measure == "ratio_ci":
        return -np.log(row.estimate), np.log(row.upper / row.lower) / (2 * Z)
    if row.measure == "rates_by_arm":
        # Delta method using between-participant SDs of annual rates.
        se = np.hypot(
            row.active_sd / (row.active_mean * np.sqrt(row.active_n)),
            row.control_sd / (row.control_mean * np.sqrt(row.control_n)),
        )
        return np.log(row.control_mean / row.active_mean), se
    raise ValueError(f"Unknown measure {row.measure}")


def retention(training):
    variance = training.index_se**2 + training.comparison_se**2
    x, y = training.index_benefit, training.comparison_benefit
    return np.clip(sum(x * y / variance) / sum(x**2 / variance), 0.0, 1.0)


def run():
    spec = json.loads((ROOT / "design.json").read_text())
    history = ROOT.parent / "confirmation_drift"
    for path, key in [
        (history / "development.csv", "development"),
        (history / "distributions.csv", "snapshot"),
        (ROOT.parent / "patient_outcomes/formulation.json", "formulation"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec[key]:
            raise ValueError(f"Changed reference {path.name}")
    train = pd.read_csv(history / "development.csv")
    if (
        len(train) != 8
        or train.study.duplicated().any()
        or set(train.disease) != set(spec["training_diseases"])
    ):
        raise ValueError(
            "Expected eight distinct programs in the two development diseases"
        )
    a, sa = oriented(pd.read_csv(ROOT / "earlier.csv").iloc[0])
    ratio = np.median(train.comparison_se / train.index_se)
    beta = retention(train)
    jackknife = np.array([retention(train.drop(index=i)) for i in train.index])
    errors = (train.comparison_benefit - jackknife * train.index_benefit) / np.hypot(
        train.comparison_se, jackknife * train.index_se
    )
    inflation = max(1.0, np.sqrt(np.mean(errors**2)))
    hist = pd.read_csv(history / "distributions.csv").set_index("quantile")
    q = hist.index.to_numpy()
    if not np.allclose(q, (np.arange(1000) + 0.5) / 1000):
        raise ValueError("Invalid quantile grid")
    z = norm.ppf(q)
    tables = []
    for factor in (0.5, 1.0, 2.0):
        sb = sa * ratio * factor
        out = a + np.hypot(sa, sb) * hist[list(TRANSFER)].copy()
        out["zero_effect"] = sb * z
        out["half_effect"] = 0.5 * a + np.hypot(0.5 * sa, sb) * z
        out["learned_retention"] = beta * a + inflation * np.hypot(beta * sa, sb) * z
        out.insert(0, "precision_factor", factor)
        tables.append(out.reset_index())
    pd.concat(tables).to_csv(ROOT / "forecasts.csv", index=False, float_format="%.15g")
    params = {
        "index_estimate": a,
        "index_se": sa,
        "se_ratio": ratio,
        "predicted_target_se": sa * ratio,
        "retention": beta,
        "leave_one_out_min": jackknife.min(),
        "leave_one_out_max": jackknife.max(),
        "variance_scale_sd": inflation,
    }
    pd.DataFrame([params]).to_csv(
        ROOT / "calibration.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    run()
