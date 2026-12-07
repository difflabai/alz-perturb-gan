"""Score prespecified service forecasts and audit uncertainty in the clinical contrasts."""

import argparse
import json
from math import sqrt
from statistics import NormalDist

import numpy as np
from forecast import ROOT, store
from metrics import difference_in_rates, welch
from scipy.stats import t

ARMS = ("treat", "usual")


def portugal(row, direction):
    n = np.array([28, 24])
    before = np.array([row[f"pre_{a}"] for a in ARMS])
    after = np.array([row[f"post_{a}"] for a in ARMS])
    change = after[:, 0] - before[:, 0]
    benefit = direction * (change[0] - change[1])
    sd0, sd1 = before[:, 1], after[:, 1]
    scenarios = {}
    for rho in (0.0, 0.5, 0.8):
        variance = sd0**2 + sd1**2 - 2 * rho * sd0 * sd1
        scenarios[str(rho)] = welch(benefit, variance / n, n)["ci"]

    # Conditional on all published SDs and sample sizes applying to the same records.
    # The total change sum of squares partitions into between- and within-arm sums.
    total = (n.sum() - 1) * row["pooled_change_sd"] ** 2
    within = total - (n.prod() / n.sum()) * benefit**2
    min_var, max_var = (sd0 - sd1) ** 2, (sd0 + sd1) ** 2
    feasible_treat_var = [
        max(min_var[0], (within - (n[1] - 1) * max_var[1]) / (n[0] - 1)),
        min(max_var[0], (within - (n[1] - 1) * min_var[1]) / (n[0] - 1)),
    ]
    if feasible_treat_var[0] > feasible_treat_var[1]:
        raise ValueError("Change and marginal variances cannot coexist")
    se_bounds = []
    for vt in feasible_treat_var:
        vc = (within - (n[0] - 1) * vt) / (n[1] - 1)
        se_bounds.append(sqrt(vt / n[0] + vc / n[1]))
    width = max(se_bounds) * t.ppf(0.975, min(n) - 1)
    return {
        "benefit": benefit,
        "change_usual": change[1],
        "change_treated": change[0],
        "implied_pooled_change": np.average(change, weights=n),
        "printed_pooled_change": row["pooled_change_mean"],
        "ci_assuming_common_within_patient_correlation": scenarios,
        "conditional_range_of_se_given_total_change_sd": sorted(se_bounds),
        "conservative_95pct_interval_given_total_change_sd": [
            benefit - width,
            benefit + width,
        ],
    }


def ancova_check(row, direction, delta_sd_precision):
    # For separate intercepts and a common slope, centered within-arm moments suffice.
    # Allow all displayed pre/post values to move by half their final printed digit.
    summary = np.array([row[arm] for arm in ARMS])
    pre, post, delta = summary[:, 0], summary[:, 1], summary[:, 2]
    a, b, c = pre[:, 1], post[:, 1], delta[:, 1]
    slope = (a**2 + b**2 - c**2).sum() / (2 * (a**2).sum())
    dx, dy = pre[0, 0] - pre[1, 0], post[0, 0] - post[1, 0]
    numerator_lo = (
        (a - 0.05) ** 2 + (b - 0.05) ** 2 - (c + delta_sd_precision) ** 2
    ).sum()
    numerator_hi = (
        (a + 0.05) ** 2 + (b + 0.05) ** 2 - (c - delta_sd_precision) ** 2
    ).sum()
    slope_bounds = [
        numerator_lo / (2 * ((a + 0.05) ** 2).sum()),
        numerator_hi / (2 * ((a - 0.05) ** 2).sum()),
    ]
    possibilities = [
        direction * (y - s * x)
        for x in [dx - 0.10, dx + 0.10]
        for y in [dy - 0.10, dy + 0.10]
        for s in slope_bounds
    ]
    return {
        "benefit_from_moments": direction * (dy - slope * dx),
        "rounding_outer_bounds": [min(possibilities), max(possibilities)],
        "reported_benefit": row["benefit"],
    }


def evaluate():
    forecasts = json.loads((ROOT / "forecasts.json").read_text())
    source = json.loads((ROOT / "source.json").read_text())
    target = json.loads((ROOT / "targets.json").read_text())
    trial = {
        "uk26": target["uk26"],
        "uk13": target["uk13"],
        "china14": target["china14"],
        "portugal13": {
            key: portugal(row, -1 if key == "adas" else 1)
            for key, row in target["portugal13"].items()
        },
    }
    scores = {}
    for outcome, forecasts_by_method in forecasts["forecast"].items():
        scores[outcome] = {}
        for method, pred in forecasts_by_method.items():
            errors = {k: abs(v[outcome]["benefit"] - pred) for k, v in trial.items()}
            scores[outcome][method] = {
                "forecast": pred,
                "abs_error": errors,
                "home_trial_mean_absolute_error": (
                    errors["uk26"] + errors["portugal13"]
                )
                / 2,
                "randomized_size_weighted_home_error": (
                    356 * errors["uk26"] + 52 * errors["portugal13"]
                )
                / 408,
            }
            if outcome == "adas":
                scores[outcome][method]["offer_at_two_points"] = bool(pred >= 2)
    source_rates = {}
    for endpoint, threshold in [("at_least_zero", 0), ("at_least_four", 4)]:
        events = source["reported_improvements"][endpoint]
        row = source["outcomes"]["adas"]
        source_rates[endpoint] = {
            "reported_rate": [
                k / n for k, n in zip(events, source["randomized"], strict=True)
            ],
            "benefit": difference_in_rates(*events, *source["randomized"]),
            "normal_approximation": [
                1 - NormalDist(m, sd).cdf(threshold)
                for m, sd in zip(row["change_mean"], row["change_sd"], strict=True)
            ],
        }
    uk_benefit = target["uk26"]["adas"]
    uptake = {}
    for definition, count in [
        ("any", 141),
        ("over_30", 91),
        ("at_least_two_per_week", 72),
    ]:
        fraction = count / 180
        uptake[definition] = {
            "fraction": fraction,
            "source_group_benefit_times_uptake": source["outcomes"]["adas"]["adjusted"]
            * fraction,
            "uk_effect_divided_by_uptake": uk_benefit["benefit"] / fraction,
            "uk_ci_divided_by_fixed_uptake": [x / fraction for x in uk_benefit["ci"]],
        }
    pt_benefit = trial["portugal13"]["adas"]["benefit"]
    china_audit = {
        key: ancova_check(
            v, 1 if key == "qol" else -1, 0.05 if key == "adas" else 0.005
        )
        for key, v in target["china14"].items()
    }
    delta = [target["china14"]["adas"][arm][2] for arm in ARMS]
    china_audit["unadjusted_welch_abs_t"] = abs(delta[0][0] - delta[1][0]) / sqrt(
        sum(s**2 / 40 for _, s in delta)
    )
    group = source["outcomes"]["adas"]
    indirect = group["adjusted"] - uk_benefit["benefit"]
    # Combine half widths of the two independent, approximately symmetric 95% intervals.
    margin = np.hypot(np.diff(group["ci"])[0] / 2, np.diff(uk_benefit["ci"])[0] / 2)
    return {
        "scores": scores,
        "uk_group_minus_home_indirect": {
            "difference": indirect,
            "ci": [indirect - margin, indirect + margin],
        },
        "source_cognitive_response": source_rates,
        "portugal": trial["portugal13"],
        "uk_uptake_scenarios": uptake,
        "portugal_extra_worsening_in_missing_treated_to_reduce_benefit_to": {
            str(cut): (pt_benefit - cut) * 28 / 10 for cut in (2, 0)
        },
        "china_moment_check": china_audit,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    store("results.json", evaluate(), p.parse_args().write)
