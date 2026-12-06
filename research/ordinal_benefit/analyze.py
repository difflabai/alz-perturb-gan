"""Score the frozen arm forecasts and bound personal treatment effects in trial data."""

import numpy as np
import pandas as pd
from bounds import independent, sampling_envelope, sharp
from scipy.stats import norm

from model import ARMS, ROOT, observed_rows


def score_vectors(prob):
    k = prob.shape[1]
    actual = np.arange(k)[:, None] <= np.arange(k - 1)
    residual = prob.cumsum(axis=1)[:, None, :-1] - actual[None, :, :]
    return {"rps": np.square(residual).mean(axis=2), "log_loss": -np.log(prob)}


def mean_se(values, ns):
    n = ns.sum(axis=1)
    av = (values * ns).sum(axis=1) / n
    variance = (ns * (values - av[:, None]) ** 2).sum(axis=1) / (n - 1)
    return av.mean(), np.sqrt((variance / n).sum()) / 2


def bound_records(trial, scenario, ns, denom):
    mass = ns / denom[:, None]
    point = sharp(mass)
    ci = sampling_envelope(ns, denom)
    between = independent(mass) if np.allclose(mass.sum(axis=1), 1) else {}
    return [
        {
            "trial": trial,
            "scenario": scenario,
            "event": event,
            "lower": lo,
            "upper": hi,
            "sampling_lower": ci[event][0],
            "sampling_upper": ci[event][1],
            "independent_patients": between.get(event),
        }
        for event, (lo, hi) in point.items()
    ]


def write(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def analyze():
    source = pd.read_csv(ROOT / "source.csv")
    levels = observed_rows(source).columns.tolist()
    trials = pd.read_csv(ROOT / "trials.csv")
    forecasts = pd.read_csv(ROOT / "forecasts.csv")
    probabilities = {}
    for method, rows in forecasts.groupby("method", sort=False):
        prob = rows.set_index("arm").loc[list(ARMS), levels].to_numpy()
        if (
            not np.isfinite(prob).all()
            or (prob <= 0).any()
            or not np.allclose(prob.sum(axis=1), 1)
        ):
            raise ValueError("Invalid forecast")
        probabilities[method] = prob
    scores = []
    comparisons = []
    predicted = []
    clinical = []
    bounds = []
    for trial, rows in trials.groupby("trial", sort=False):
        rows = rows.set_index("arm").loc[list(ARMS)].reset_index()
        ns = observed_rows(rows[["arm", "population", *levels]]).to_numpy()
        n = ns.sum(axis=1)
        if rows.role.nunique() != 1:
            raise ValueError("Trial roles differ by arm")
        role = rows.role.iloc[0]
        if role == "source" and not np.array_equal(
            ns, observed_rows(source).to_numpy()
        ):
            raise ValueError("Clinical data differ from frozen training counts")
        for i, level in enumerate(levels):
            a, c = ns[:, i]
            rates = ns[:, i:].sum(axis=1) / n
            clinical.append(
                {
                    "trial": trial,
                    "category": level,
                    "active_n": n[0],
                    "control_n": n[1],
                    "active_count": a,
                    "control_count": c,
                    "active_at_or_above": rates[0],
                    "control_at_or_above": rates[1],
                    "difference_at_or_above": rates[0] - rates[1],
                }
            )
        bounds.extend(bound_records(trial, "documented", ns, n))
        total = rows.population.to_numpy()
        if (total != n).any():
            bounds.extend(bound_records(trial, "all_randomized", ns, total))
        imputed = rows.imputed_lowest.to_numpy()
        if imputed.any():
            known = ns.copy()
            known[:, 0] -= imputed
            bounds.extend(
                bound_records(trial, "all_randomized_measured_only", known, total)
            )
        if role not in ("validation", "external"):
            continue
        observed = sharp(ns / n[:, None])
        vectors = {
            method: score_vectors(prob) for method, prob in probabilities.items()
        }
        for method, metrics in vectors.items():
            scores.append(
                dict(
                    trial=trial,
                    method=method,
                    **{key: mean_se(v, ns)[0] for key, v in metrics.items()},
                )
            )
            for event, (lo, hi) in sharp(probabilities[method]).items():
                actual = observed[event]
                predicted.append(
                    {
                        "trial": trial,
                        "method": method,
                        "event": event,
                        "forecast_lower": lo,
                        "forecast_upper": hi,
                        "observed_lower": actual[0],
                        "observed_upper": actual[1],
                        "endpoint_mae": (abs(lo - actual[0]) + abs(hi - actual[1])) / 2,
                    }
                )
        for reference in ("observed", "pooled"):
            for metric, values in vectors["primary_soft"].items():
                diff, se = mean_se(values - vectors[reference][metric], ns)
                half = norm.ppf(0.975) * se
                comparisons.append(
                    {
                        "trial": trial,
                        "reference": reference,
                        "metric": metric,
                        "difference": diff,
                        "lower": diff - half,
                        "upper": diff + half,
                        "favors_primary": bool(diff + half < 0),
                    }
                )
    write("clinical", clinical)
    write("bounds", bounds)
    write("scores", scores)
    write("comparisons", comparisons)
    write("forecast_bounds", predicted)


if __name__ == "__main__":
    analyze()
