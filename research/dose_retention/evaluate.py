"""Compare the restored lower-dose outcomes with anchors, accounting for their shared comparator."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parent
ARMS = ["comparator", "lower", "higher"]


def box_bounds(weights, bounds):
    left, right = bounds.T
    return float(weights @ np.where(weights >= 0, left, right)), float(
        weights @ np.where(weights >= 0, right, left)
    )


def mover(weights, rate, wilson):
    center = float(weights @ rate)
    lo, hi = wilson.T
    lower_radius = np.linalg.norm(weights * (rate - np.where(weights >= 0, lo, hi)))
    upper_radius = np.linalg.norm(weights * (rate - np.where(weights >= 0, hi, lo)))
    return center - lower_radius, center + upper_radius


def exact_box(count, size):
    # Three binomial intervals give joint coverage of at least 95% by Bonferroni.
    tail = 0.05 / (2 * len(count))
    return np.array(
        [
            (
                0.0 if y == 0 else beta.ppf(tail, y, n - y + 1),
                1.0 if y == n else beta.ppf(1 - tail, y + 1, n - y),
            )
            for y, n in zip(count, size)
        ]
    )


def main():
    anchors = pd.read_csv(ROOT / "anchors.csv")
    held_out = pd.read_csv(ROOT / "lower.csv")
    table = pd.concat([anchors, held_out]).set_index("arm")
    if (
        len(table) != 3
        or set(table.index) != set(ARMS)
        or list(held_out.arm) != ["lower"]
    ):
        raise ValueError("Expected distinct comparator, lower and higher arms")
    table = table.loc[ARMS]
    values = table[["randomized", "assessed", "favorable"]].to_numpy()
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Participant counts must be integers")
    randomized, size, count = values.T
    if np.any((size <= 0) | (count < 0) | (count > size) | (size > randomized)):
        raise ValueError("Invalid participant counts")
    rate = count / size
    wilson = np.array(
        [
            binomtest(y, n).proportion_ci(0.95, method="wilson")
            for y, n in zip(count, size)
        ]
    )
    exact = exact_box(count, size)
    missing = np.column_stack(
        (count / randomized, (count + randomized - size) / randomized)
    )
    contrasts = {
        "higher minus comparator": [-1, 0, 1],
        "lower minus comparator": [-1, 1, 0],
        "lower minus higher": [0, 1, -1],
    }
    for fraction in [0.5, 0.8, 1.0]:
        contrasts[f"retain {fraction:.0%}"] = [fraction - 1, 1, -fraction]
    rows = []
    for name, w in contrasts.items():
        w = np.asarray(w)
        lo, hi = mover(w, rate, wilson)
        slo, shi = box_bounds(w, exact)
        mlo, mhi = box_bounds(w, missing)
        rows.append(
            {
                "contrast": name,
                "estimate": w @ rate,
                "lower95": lo,
                "upper95": hi,
                "simultaneous_lower95": slo,
                "simultaneous_upper95": shi,
                "missing_lower": mlo,
                "missing_upper": mhi,
            }
        )
    result = pd.DataFrame(rows).set_index("contrast")
    result.to_csv(ROOT / "contrasts.csv", float_format="%.12g")
    fractions = {}
    for name in ["retain 50%", "retain 80%", "retain 100%"]:
        fractions[name] = {
            k: bool(
                result.loc["higher minus comparator", c] > 0 and result.loc[name, c] > 0
            )
            for k, c in [
                ("pointwise", "lower95"),
                ("simultaneous", "simultaneous_lower95"),
                ("all_missing_assignments", "missing_lower"),
            ]
        }
    c, l, h = rate
    retention = {
        "fraction_point_estimate": float((l - c) / (h - c)) if h > c else None,
        "thresholds": fractions,
    }
    (ROOT / "retention.json").write_text(
        json.dumps(retention, indent=2, allow_nan=False) + "\n"
    )

    predictions = pd.read_csv(ROOT / "frozen.csv")
    scores = []
    for row in predictions.itertuples(index=False):
        if not 0 <= row.prediction <= 1:
            raise ValueError("Out-of-range prediction")
        p = np.clip(row.prediction, 1e-12, 1 - 1e-12)
        loss = -l * np.log(p) - (1 - l) * np.log1p(-p)
        scores.append(
            {
                "source": row.source,
                "assumption": row.assumption,
                "forecast": row.prediction,
                "observed": l,
                "absolute_error_pp": 100 * abs(row.prediction - l),
                "log_loss": loss,
            }
        )
    scores = pd.DataFrame(scores)
    scores.to_csv(ROOT / "scores.csv", index=False, float_format="%.12g")
    comparisons = []
    simple = scores.loc[scores.source == "observed"]
    for model in scores.loc[scores.source != "observed"].itertuples():
        for ref in simple.itertuples():
            pm, pr = np.clip([model.forecast, ref.forecast], 1e-12, 1 - 1e-12)
            event = np.log(pr / pm)
            nonevent = np.log((1 - pr) / (1 - pm))
            limits = np.sort(nonevent + wilson[1] * (event - nonevent))
            comparisons.append(
                {
                    "source": model.source,
                    "assumption": model.assumption,
                    "reference": ref.assumption,
                    "loss_difference": model.log_loss - ref.log_loss,
                    "lower95": limits[0],
                    "upper95": limits[1],
                }
            )
    pd.DataFrame(comparisons).to_csv(
        ROOT / "loss_differences.csv", index=False, float_format="%.12g"
    )
    metrics = ["absolute_error_pp", "log_loss"]
    benchmark = scores.loc[scores.source == "observed", metrics].min()
    decisions = []
    for row in scores.loc[scores.source != "observed"].itertuples():
        wins = bool(
            row.absolute_error_pp < benchmark.absolute_error_pp
            and row.log_loss < benchmark.log_loss
        )
        decisions.append(
            {
                "source": row.source,
                "assumption": row.assumption,
                "beats_all_references": wins,
            }
        )
    (ROOT / "decision.json").write_text(json.dumps(decisions, indent=2) + "\n")


if __name__ == "__main__":
    main()
