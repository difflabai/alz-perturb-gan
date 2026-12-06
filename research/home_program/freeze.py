"""Predict the later trial estimate using only the earlier effect and target precision."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
Z = norm.ppf(0.975)
TRANSFER = ("unchanged", "empirical", "predictive_t", "primary", "challenger")


def run(*, study=ROOT):
    design = json.loads((study / "design.json").read_text())
    historical = ROOT.parent / "confirmation_drift/distributions.csv"
    formula = ROOT.parent / "patient_outcomes/formulation.json"
    for path, field in [(historical, "snapshot"), (formula, "formulation_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != design[field]:
            raise ValueError(f"Unexpected change to {path.name}")
    earlier = pd.read_csv(study / "index.csv").iloc[0]
    target = pd.read_csv(study / "precision.csv").iloc[0]
    if earlier.trial != design["index"] or target.trial != design["target"]:
        raise ValueError("Trial identity mismatch")
    if not earlier.lower < earlier.estimate < earlier.upper or not target.ci_width > 0:
        raise ValueError("Invalid estimate precision")
    index_se = (earlier.upper - earlier.lower) / (2 * Z)
    target_se = target.ci_width / (2 * Z)
    history = pd.read_csv(historical)
    q = (np.arange(1000) + 0.5) / 1000
    if not np.allclose(q, history["quantile"]):
        raise ValueError("Invalid frozen probability grid")
    out = pd.DataFrame({"quantile": q})
    for method in TRANSFER:
        out[method] = earlier.estimate + np.hypot(index_se, target_se) * history[method]
    out["zero_effect"] = target_se * norm.ppf(q)
    out["half_effect"] = 0.5 * earlier.estimate + np.hypot(
        0.5 * index_se, target_se
    ) * norm.ppf(q)
    if not np.isfinite(out).all().all() or (np.diff(out, axis=0) < 0).any():
        raise ValueError("Invalid predictive distribution")
    out.to_csv(study / "forecasts.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    run()
