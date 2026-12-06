"""Score the arm-specific forecasts on the previously evaluated nutrition outcomes."""

import json
import sys
from pathlib import Path

from analyze import weighted_scores
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "treatment_timing"))
from forecast import design, read, write

sys.path.insert(0, str(ROOT.parent / "arm_transport"))
from score import brier, paired_bounds


def forecasts(name):
    grouped = {}
    for row in read(name, study=ROOT):
        group = grouped.setdefault((row["setting"], row["model"]), {})
        if row["arm"] in group:
            raise ValueError("Duplicate arm in forecast table")
        group[row["arm"]] = row
    return grouped


def main():
    spec, arms, counts = design(study=ROOT)
    original = forecasts("frozen.csv")
    separate = forecasts("arm_forecasts.csv")
    seed_rows = read("arm_seed_risks.csv", study=ROOT)
    effects = {r["setting"]: r for r in read("effects.csv", study=ROOT)}
    references = ["primary", "empirical", "jeffreys", "pooled", "carry_forward"]
    primary = next(r["setting"] for r in spec["evaluations"] if r["role"] == "primary")
    metrics, comparisons = [], []
    for (setting, variant), prediction in separate.items():
        outcome = effects[setting]
        observed, limits = [], []
        for role in ("active", "control"):
            k, n = (
                int(outcome[f"{role}_interval_{field}"]) for field in ("events", "n")
            )
            observed.append(k / n)
            limits.append(binomtest(k, n).proportion_ci(confidence_level=0.975))
        pred = [float(prediction[a]["interval_probability"]) for a in arms]
        cumulative = [float(prediction[a]["cumulative_probability"]) for a in arms]
        actual_difference = float(outcome["difference"])
        estimate = cumulative[0] - cumulative[1]
        score = brier(pred, observed)
        metrics.append(
            {
                "setting": setting,
                "variant": variant,
                "mean_brier": score,
                "interval_difference": pred[0] - pred[1],
                "cumulative_difference": estimate,
                "observed_cumulative_difference": actual_difference,
                "contrast_error": abs(estimate - actual_difference),
            }
        )
        for reference in references:
            ref = original[setting, reference]
            fixed = [float(ref[a]["interval_probability"]) for a in arms]
            ref_difference = float(ref[arms[0]]["cumulative_probability"]) - float(
                ref[arms[1]]["cumulative_probability"]
            )
            lower, upper = paired_bounds(pred, fixed, limits)
            comparisons.append(
                {
                    "setting": setting,
                    "variant": variant,
                    "reference": reference,
                    "delta_brier": score - brier(fixed, observed),
                    "lower95": lower,
                    "upper95": upper,
                    "delta_contrast_error": abs(estimate - actual_difference)
                    - abs(ref_difference - actual_difference),
                }
            )
    target = [
        r for r in comparisons if r["setting"] == primary and r["variant"] == "primary"
    ]
    if {r["reference"] for r in target} != set(references) or len(target) != len(
        references
    ):
        raise ValueError("Primary setting is missing a reference")
    risks = []
    for a in arms:
        vals = [
            float(r["source_risk"])
            for r in seed_rows
            if r["arm"] == a and r["variant"] == "primary"
        ]
        risks.append(sum(vals) / len(vals))
    actual = [counts[a][0] / counts[a][1] for a in arms]
    direction = (risks[0] - risks[1]) * (actual[0] - actual[1]) > 0
    point = all(r["delta_brier"] < 0 and r["delta_contrast_error"] < 0 for r in target)
    bounds = all(r["upper95"] < 0 for r in target)
    decision = {
        "primary_setting": primary,
        "source_direction_recovered": direction,
        "best_on_both_point_metrics": point,
        "brier_bounds_clear_all_references": bounds,
        "retain_for_independent_validation": direction and point and bounds,
    }
    weighted_scores(forecasts="arm_forecasts.csv", output="arm_weighted_scores.csv")
    write("arm_metrics.csv", metrics, study=ROOT)
    write("arm_comparisons.csv", comparisons, study=ROOT)
    (ROOT / "arm_decision.json").write_text(json.dumps(decision, indent=2) + "\n")


if __name__ == "__main__":
    main()
