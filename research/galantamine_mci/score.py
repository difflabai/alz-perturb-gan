"""Evaluate documented diagnoses and quantify sensitivity to incomplete follow-up."""

import argparse
import json
from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.proportion import confint_proportions_2indep

ROOT = Path(__file__).resolve().parent


def binary(events, totals):
    e, c = events
    n, m = totals
    lo, hi = confint_proportions_2indep(e, n, c, m, compare="diff", method="newcomb")
    return {
        "active_minus_placebo_pp": 100 * (e / n - c / m),
        "newcombe_95_pp": [100 * lo, 100 * hi],
    }


def censor_minimum(total, events, displayed_pct):
    # A censor before an event can only increase the estimated event probability.
    # Placing every censor first gives the maximum KM risk for that censor count.
    low = (Fraction(str(displayed_pct)) - Fraction(1, 20)) / 100
    high = low + Fraction(1, 1000)
    count = max(0, ceil(total - events / low))
    witness = Fraction(events, total - count)
    assert low <= witness < high
    assert count == 0 or Fraction(events, total - count + 1) < low
    return count


def pooled(studies, extra=(0, 0)):
    tables = []
    for row, add in zip(studies, extra, strict=True):
        a, c = row["documented"]
        n, m = row["analyzed"]
        tables.append([[a + add, n - a - add], [c, m - c]])
    table = StratifiedTable(np.stack(tables, axis=2))
    return {
        "odds_ratio": table.oddsratio_pooled,
        "interval": list(table.oddsratio_pooled_confint()),
    }


def tip_interval(studies):
    """Earliest loss of nominal significance over every split of extra treated events."""
    limit = sum(s["analyzed"][0] - s["documented"][0] for s in studies)
    for count in range(limit + 1):
        allocations = []
        for left in range(count + 1):
            extra = [left, count - left]
            if any(
                k > r["analyzed"][0] - r["documented"][0]
                for k, r in zip(extra, studies, strict=True)
            ):
                continue
            if pooled(studies, extra)["interval"][1] >= 1:
                allocations.append(extra)
        if allocations:
            return {"events": count, "allocations": allocations}
    raise ValueError("No feasible tipping point")


def policies(fewer):
    return {str(t): bool(fewer > 0 and fewer >= t) for t in (0, 2, 5)}


def analyze():
    evidence = json.loads((ROOT / "evidence.json").read_text())
    forecasts = json.loads((ROOT / "forecasts.json").read_text())
    assert forecasts["arms"] == evidence["arms"]
    studies = evidence["mci"]
    summaries = []
    for r in studies:
        y, n = r["documented"], r["analyzed"]
        risk = binary(y, n)
        published_diff = r["published_percent"][0] - r["published_percent"][1]
        summaries.append(
            {
                **risk,
                "published_24m_difference_pp": published_diff,
                "min_censored_before_final_event_if_same_risk_set": [
                    censor_minimum(a, b, c)
                    for a, b, c in zip(n, y, r["published_percent"], strict=True)
                ],
                "additional_treated_events_to_erase_crude_benefit": max(
                    0, ceil(Fraction(y[1] * n[0], n[1])) - y[0]
                ),
                "observed_count_thresholds": policies(-risk["active_minus_placebo_pp"]),
                "published_risk_thresholds": policies(-published_diff),
            }
        )
    y = np.array(studies[1]["documented"])
    n = np.array(studies[1]["analyzed"])
    perf = {}
    for name, pair in forecasts["documented_conversion"].items():
        p = np.array(pair)
        delta = (p[0] - p[1]) * 100
        rates = y / n
        w = n / n.sum()
        mean_error = np.sum(w * (p - rates))
        contrast_error = (p[0] - p[1]) - (rates[0] - rates[1])
        perf[name] = {
            "mean_target_risk": y.sum() / n.sum(),
            "mean_predicted_risk": np.sum(w * p),
            "brier_excess_from_overall_risk": mean_error**2,
            "brier_excess_from_contrast": w.prod() * contrast_error**2,
            "predicted_active_minus_placebo_pp": delta,
            "target_brier": (y * (1 - p) ** 2 + (n - y) * p**2).sum() / n.sum(),
            "absolute_difference_error_pp": abs(
                delta - summaries[1]["active_minus_placebo_pp"]
            ),
            "thresholds": policies(-delta),
        }
    mortality = evidence["mci_mortality"]
    return {
        "studies": summaries,
        "count_meta": pooled(studies),
        "pooled_interval_tipping": tip_interval(studies),
        "model_transfer": perf,
        "mortality": {
            k: binary(v, mortality["n"]) for k, v in mortality.items() if k != "n"
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    value = json.dumps(analyze(), indent=2, allow_nan=False) + "\n"
    path = ROOT / "results.json"
    if p.parse_args().write:
        path.write_text(value)
    else:
        assert value == path.read_text()
