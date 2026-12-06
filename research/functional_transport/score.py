"""Score independent participants and count missed shortfalls at fixed assessment capacity."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT / "design.json").read_text())
BASELINES = ["source_mean", "carry_forward", "mean_change", "linear", "source_kernel"]


def status(earlier, later):
    if DESIGN["rule"] == "above_level":
        return later.gt(DESIGN["threshold"]).where(later.notna())
    change = later - earlier
    return change.lt(DESIGN["threshold"]).where(change.notna())


def allocation(frame):
    n = len(frame)
    selected = frame.nsmallest((n + 1) // 2, "priority")
    missed = frame.loc[~frame.key.isin(selected.key)]
    found = int(selected.shortfall.sum())
    observed_misses = int(missed.shortfall.sum())
    return {
        "participants": n,
        "slots": len(selected),
        "known_found": found,
        "unknown_selected": int(selected.shortfall.isna().sum()),
        "known_missed": observed_misses,
        "unknown_missed": int(missed.shortfall.isna().sum()),
        "max_missed": observed_misses + int(missed.shortfall.isna().sum()),
    }


def stratified_samples(frame):
    rng = np.random.default_rng(8642)
    blocks = [np.flatnonzero(frame.arm.eq(a)) for a in sorted(frame.arm.unique())]
    return np.column_stack(
        [rng.choice(ix, size=(5000, len(ix)), replace=True) for ix in blocks]
    )


def wilson(events, total):
    z = norm.ppf(0.975)
    p = events / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    delta = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return center - delta, center + delta


def clinical(target):
    rows = []
    for arm, d in target.groupby("arm"):
        n = len(d)
        known = d.shortfall.dropna()
        n_events, n_known = int(known.sum()), len(known)
        lo, hi = wilson(n_events, n_known) if n_known else (np.nan, np.nan)
        rows.append(
            {
                "arm": arm,
                "randomized": n,
                "earlier_measured": int(d.earlier.notna().sum()),
                "later_measured": int(d.later.notna().sum()),
                "measured_status": n_known,
                "shortfalls": n_events,
                "unknown": n - n_known,
                "measured_risk": n_events / n_known if n_known else np.nan,
                "measured_wilson_low": lo,
                "measured_wilson_high": hi,
                "full_risk_min": n_events / n,
                "full_risk_max": (n_events + n - n_known) / n,
            }
        )
    arms = pd.DataFrame(rows).set_index("arm")
    arms.to_csv(ROOT / "arms.csv", float_format="%.9f")
    a, b = (arms.loc[DESIGN[k]] for k in ("active", "control"))
    diff = a.measured_risk - b.measured_risk
    # Newcombe score interval for independent measured proportions (method 10).
    lo = diff - np.hypot(
        a.measured_risk - a.measured_wilson_low,
        b.measured_wilson_high - b.measured_risk,
    )
    hi = diff + np.hypot(
        a.measured_wilson_high - a.measured_risk,
        b.measured_risk - b.measured_wilson_low,
    )
    return {
        "measured_risk_difference": diff,
        "measured_95_low": lo,
        "measured_95_high": hi,
        "randomized_missing_lower": a.full_risk_min - b.full_risk_max,
        "randomized_missing_upper": a.full_risk_max - b.full_risk_min,
    }


def main():
    inputs = pd.read_csv(ROOT / "target_inputs.csv")
    outcomes = pd.read_csv(ROOT / "target_outcomes.csv")
    if set(inputs.key) != set(outcomes.key):
        raise ValueError("External participant roster differs")
    target = inputs.merge(outcomes, on="key", validate="one_to_one").sort_values("key")
    target["shortfall"] = status(target.earlier, target.later)
    combined = pd.read_csv(ROOT / "forecasts.csv").merge(
        target, on="key", validate="many_to_one"
    )
    clinical_effect = clinical(target)
    selected, metrics, paired = [], [], []
    errors = {}
    paired_target = target.dropna(subset=["earlier", "later"])
    ix = stratified_samples(paired_target)
    for method, frame in combined.groupby("method"):
        paired_frame = frame.dropna(subset=["earlier", "later"]).sort_values("key")
        for name, group in [("full", frame), ("paired", paired_frame)]:
            selected.append(dict(method=method, cohort=name, **allocation(group)))
        if method == "earlier_severity":
            continue
        err = paired_frame.forecast.to_numpy() - paired_frame.later.to_numpy()
        if not np.isfinite(err).all():
            raise ValueError("Missing forecast for a scoreable patient")
        errors[method] = abs(err)
        if not np.array_equal(paired_target.key, paired_frame.key):
            raise ValueError(
                "Bootstrap requires the same held-out participants for every model"
            )
        low, high = np.quantile(np.abs(err)[ix].mean(axis=1), [0.025, 0.975])
        metrics.append(
            {
                "method": method,
                "measured": len(err),
                "mae": abs(err).mean(),
                "mae_low": low,
                "mae_high": high,
                "bias": err.mean(),
            }
        )
    for variant in ("primary", "challenger"):
        for baseline in BASELINES:
            diff = errors[variant] - errors[baseline]
            low, high = np.quantile(diff[ix].mean(axis=1), [0.025, 0.975])
            paired.append(
                {
                    "variant": variant,
                    "comparator": baseline,
                    "mae_difference": diff.mean(),
                    "low": low,
                    "high": high,
                }
            )
    pd.DataFrame(paired).to_csv(
        ROOT / "paired_errors.csv", index=False, float_format="%.9f"
    )
    metrics = pd.DataFrame(metrics).set_index("method")
    metrics.to_csv(ROOT / "metrics.csv", float_format="%.9f")
    all_slots = pd.DataFrame(selected)
    all_slots.to_csv(ROOT / "allocation.csv", index=False)
    slots = all_slots.loc[all_slots.cohort.eq("full")].set_index("method")
    simple = slots.loc[[*BASELINES, "earlier_severity"]]
    decisions = {
        model: bool(
            metrics.loc[model, "mae"] < metrics.loc[BASELINES, "mae"].min()
            and slots.loc[model, "known_found"] > simple.known_found.max()
            and slots.loc[model, "max_missed"] <= simple.max_missed.min()
        )
        for model in ["primary", "challenger"]
    }
    (ROOT / "decision.json").write_text(
        json.dumps(
            {"advance": decisions, "randomized_contrast": clinical_effect},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
