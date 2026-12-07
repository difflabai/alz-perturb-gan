"""Score the frozen disease-stage forecasts and compare late functional outcomes."""

import argparse
import json
from itertools import product

import numpy as np
from function import RANDOMIZED
from progression import ARMS, ROOT, record
from scipy.stats import norm, t


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def progression_scores():
    target = load("plus")["risk"]
    training = load("forecasts")
    actual = np.array(target["semaglutide"])
    placebo = np.array(target["placebo"])
    results = {}
    predictions = {"local placebo": placebo}
    for key, source in training.items():
        treated = np.array(source["semaglutide"])
        predictions[key + " direct"] = treated
        predictions[key + " calibrated"] = np.clip(
            placebo + (treated - source["placebo"]), 0, 1
        )
    for key, prediction in predictions.items():
        error = np.abs(prediction - actual)
        results[key] = {
            "prediction": prediction.tolist(),
            "absolute_error": error.tolist(),
            "mean_absolute_error": error.mean(),
            "last_error": error[-1],
        }
    return results


def contrast(means, ses, ns):
    variance = np.square(ses)
    se = np.sqrt(variance.sum())
    df = variance.sum() ** 2 / (variance**2 / (np.array(ns) - 1)).sum()
    delta = means[0] - means[1]
    margin = t.ppf(0.975, df) * se
    return {
        "difference": delta,
        "se": se,
        "ci": [delta - margin, delta + margin],
        "p": 2 * t.sf(abs(delta / se), df),
    }


def visit(values, trial):
    ns = [values[a]["n"] for a in ARMS]
    means = [values[a]["mean"] for a in ARMS]
    ses = [
        values[a]["se"]
        if "se" in values[a]
        else values[a]["sd"] / np.sqrt(values[a]["n"])
        for a in ARMS
    ]
    result = contrast(means, ses, ns)
    missing = 1 - np.array(ns) / RANDOMIZED[trial]
    result.update(
        {
            "n": ns,
            "observed_fraction": (1 - missing).tolist(),
            "unobserved_treated_decrement_to_zero": result["difference"] / missing[0],
            "symmetric_decrement_per_arm_to_zero": result["difference"] / missing.sum(),
        }
    )
    return result


def combine(left, right):
    effects = np.array([left["difference"], right["difference"]])
    ses = np.array([left["se"], right["se"]])
    weights = 1 / ses**2
    pooled = np.average(effects, weights=weights)
    half = norm.ppf(0.975) / np.sqrt(weights.sum())
    gap = effects[1] - effects[0]
    width = norm.ppf(0.975) * np.linalg.norm(ses)
    return {
        "common_effect": pooled,
        "ci": [pooled - half, pooled + half],
        "plus_minus_evoke": gap,
        "gap_ci": [gap - width, gap + width],
    }


def late_function():
    all_sources = {}
    for source, trials in load("function").items():
        results = {
            (trial, week): visit(row, trial)
            for trial, visits in trials.items()
            for week, row in visits.items()
        }
        # Holm remains valid under repeat observations within a trial.
        previous = 0
        for i, key in enumerate(sorted(results, key=lambda item: results[item]["p"])):
            previous = max(previous, min(1, (len(results) - i) * results[key]["p"]))
            results[key]["holm_p"] = previous
        pooled = {
            w: combine(results["evoke", w], results["plus", w]) for w in ("130", "156")
        }
        all_sources[source] = {
            "visits": {f"{k}-{w}": v for (k, w), v in results.items()},
            "pooled": pooled,
        }
    return all_sources


def pixel_sensitivity():
    output = {}
    for trial, data in load("function")["lancet"].items():
        for week, arms in data.items():
            ps = []
            ds = []
            # Each upper and lower cap can move independently by up to two pixels.
            point_per_2px = 2 * 12 / (644 if trial == "evoke" else 645)
            for offsets in product([-point_per_2px, 0, point_per_2px], repeat=4):
                means = []
                ses = []
                for i, a in enumerate(ARMS):
                    lo, hi = offsets[2 * i : 2 * i + 2]
                    means.append(arms[a]["mean"] + (lo + hi) / 2)
                    ses.append(arms[a]["se"] + (hi - lo) / 2)
                value = contrast(means, ses, [arms[a]["n"] for a in ARMS])
                ps.append(value["p"])
                ds.append(value["difference"])
            output[f"{trial}-{week}"] = {
                "difference_range": [min(ds), max(ds)],
                "p_range": [min(ps), max(ps)],
            }
    return output


def curve_reading_sensitivity():
    """Range of model minus local-placebo error with ±3 pixels on each target arm."""
    held = load("plus")["risk"]
    center = np.subtract(held["semaglutide"], held["placebo"])
    result = {}
    for variant in ["primary", "challenger"]:
        rates = load("forecasts")[variant]
        offsets = np.subtract(rates["semaglutide"], rates["placebo"])
        intervals = []
        for value, offset in zip(center, offsets, strict=True):
            low, high = value - 6 / 419, value + 6 / 419
            # The difference of absolute errors is linear between the two kinks.
            points = np.clip([low, high, 0, offset], low, high)
            gaps = np.abs(points - offset) - np.abs(points)
            intervals.append([gaps.min(), gaps.max()])
        result[variant] = {
            "last_error_difference": intervals[-1],
            "mean_error_difference": np.mean(intervals, axis=0).tolist(),
        }
    return result


def evaluate():
    registered = load("registry")
    registry = {}
    for outcome in ("adl", "cdr_sb"):
        values = {
            trial: visit(row[outcome], trial) for trial, row in registered.items()
        }
        registry[outcome] = {
            **values,
            "pooled": combine(values["evoke"], values["plus"]),
        }
    return {
        "progression": progression_scores(),
        "late_function": late_function(),
        "pixel_sensitivity": pixel_sensitivity(),
        "target_curve_reading_sensitivity": curve_reading_sensitivity(),
        "registry_week156": registry,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record(ROOT / "results.json", evaluate(), p.parse_args().write)
