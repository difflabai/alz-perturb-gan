"""Apply frozen forecasts to the reserved arms and the named external trial."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ["null", "pooled", "shrinkage", "primary", "challenger"]


def score_internal(forecasts):
    held = pd.read_csv(ROOT / "reserved.csv")
    split = json.loads((ROOT / "split.json").read_text())
    if set(held.study) != set(split["reserved"]) or set(held.study).intersection(
        split["fit"]
    ):
        raise ValueError("reserved trial identities do not match the frozen split")
    predictions = held.merge(
        forecasts, on="condition", how="left", validate="many_to_one"
    )
    predictions["null"] = 0.0
    # An unseen class has no observed studies and two pooled pseudo-trials.
    pooled = forecasts.pooled.iloc[0]
    predictions[["pooled", "shrinkage"]] = predictions[["pooled", "shrinkage"]].fillna(
        pooled
    )
    predictions["fitting_studies"] = predictions.fitting_studies.fillna(0).astype(int)
    predictions.to_csv(ROOT / "reserved_predictions.csv", index=False)
    covered = predictions[predictions.primary.notna()]
    by_study = pd.DataFrame(index=sorted(set(covered.study)))
    direction = {}
    for method in METHODS:
        error = (covered[method] - covered.effect).abs()
        by_study[method] = error.groupby(covered.study).mean()
        direction[method] = float(
            (np.sign(covered[method]) == np.sign(covered.effect))
            .groupby(covered.study)
            .mean()
            .mean()
        )
    by_study.to_csv(ROOT / "trial_errors.csv", index_label="study")
    maes = by_study.mean()
    best = min(maes.pooled, maes.shrinkage)
    draws = np.random.default_rng(20261205).integers(
        len(by_study), size=(10000, len(by_study))
    )
    comparison = {}
    for method in ("primary", "challenger"):
        delta = (by_study[method] - by_study.shrinkage).to_numpy()
        limits = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        gain = float(1 - maes[method] / best)
        comparison[method] = {
            "relative_gain_vs_best": gain,
            "delta_vs_shrinkage": float(delta.mean()),
            "paired_95_percentile_interval": limits.tolist(),
            "clears_gate": bool(len(by_study) >= 5 and gain >= 0.10 and limits[1] < 0),
        }
    return {
        "fitting_trials": len(split["fit"]),
        "reserved_trials": held.study.nunique(),
        "scored_trials": len(by_study),
        "scored_arms": len(covered),
        "reserved_arms": len(held),
        "unsupported_reserved_conditions": sorted(
            set(held.condition) - set(covered.condition)
        ),
        "mae_on_common_trials": maes.to_dict(),
        "direction_on_common_trials": direction,
        "empirical_mae_on_all_reserved": {
            m: float(
                (predictions[m] - predictions.effect)
                .abs()
                .groupby(predictions.study)
                .mean()
                .mean()
            )
            for m in METHODS[:3]
        },
        "comparison": comparison,
    }


def observation(spec):
    if "active_events" in spec:
        return float(
            np.log(
                (spec["active_events"] / spec["active_n"])
                / (spec["comparator_events"] / spec["comparator_n"])
            )
        )
    if "reported_risk_ratio" in spec:
        return float(np.log(spec["reported_risk_ratio"]))
    return spec["published_difference"]


def score_external(forecasts):
    spec = json.loads((ROOT / "external_trial.json").read_text())
    observed = observation(spec)
    indexed = forecasts.set_index("condition")
    predicted = indexed.loc[spec["active_condition"], METHODS].copy()
    if spec.get("comparator_condition"):
        predicted -= indexed.loc[spec["comparator_condition"], METHODS]
    return {
        "trial": spec["id"],
        "scale": spec["scale"],
        "observed": float(observed),
        "predictions": {
            k: float(v) if np.isfinite(v) else None for k, v in predicted.items()
        },
        "absolute_errors": {
            k: float(abs(v - observed)) if np.isfinite(v) else None
            for k, v in predicted.items()
        },
    }


def main():
    table = pd.read_csv(ROOT / "forecasts.csv")
    result = {"internal": score_internal(table), "external": score_external(table)}
    second = json.loads((ROOT / "second_forecast.json").read_text())
    measured = json.loads((ROOT / "second_observation.json").read_text())
    if measured["id"] not in second["target"]["trial"].split(" / "):
        raise ValueError("second forecast and observation identify different trials")
    observed = observation(measured)
    result["second_external"] = {
        "trial": second["target"]["trial"],
        "scale": measured["scale"],
        "observed": observed,
        "predictions": second["predictions"],
        "absolute_errors": {
            key: None if value is None else abs(value - observed)
            for key, value in second["predictions"].items()
        },
    }
    (ROOT / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
