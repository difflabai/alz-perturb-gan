"""Score held-trial diagnosis timing and bound the missing interval-specific subtypes."""

import argparse
import json

import numpy as np
from data import ARMS, ROOT, TRIALS, record, source


def probabilities(counts):
    return counts / counts.sum(axis=1, keepdims=True)


def forecast(held, train, variant):
    counts, digest = source(train)
    draws = []
    for seed in (22, 251):
        f = json.loads((ROOT / "fits" / f"{held}-{variant}-{seed}.json").read_text())
        hist = np.array(f["draw_counts"])
        if (
            f["training_sha256"] != digest
            or f["held_trial"] != held
            or f["training_trial"] != train
            or f["variant"] != variant
            or f["seed"] != seed
            or f["draws_per_arm"] != 4096
            or not np.array_equal(f["training_participant_counts"], counts)
            or hist.shape != (2, 6)
            or np.any(hist < 0)
            or np.any(hist.sum(axis=1) != 4096)
        ):
            raise ValueError("Forecast does not match the independent training source")
        draws.append(probabilities(hist))
    return np.mean(draws, axis=0)


def contrasts(mass):
    return {
        "fifth_interval": mass[1, 4] - mass[0, 4],
        "all_five": mass[0, -1] - mass[1, -1],
    }


def score(mass, truth):
    f = np.cumsum(mass[:, :5], axis=1)
    p = np.cumsum(truth[:, :5], axis=1)
    errors = p * (1 - f) ** 2 + (1 - p) * f**2
    return {
        "arm_landmark_forecast": f.tolist(),
        "mean_landmark_brier": errors.mean(),
        "mean_arm_landmark_absolute_error": np.abs(p - f).mean(),
        "drug_minus_placebo": contrasts(mass),
    }


def broad_bounds(trial, groups):
    feasible = []
    denominators = []
    for arm in ARMS:
        g = groups[arm]
        n = g["at_risk"][0]
        last = g["first_diagnoses"][4]
        primary, broad = (
            g["all_period_primary"],
            g["all_period_alzheimer_including_mixed"],
        )
        if trial == "guidage":
            # Mixed cases are additional. Their timing is unknown.
            low, high = last, last + min(broad - primary, g["at_risk"][4] - last)
        else:
            # AD cases are a subset of the complete all-dementia tally.
            low, high = max(0, broad - (primary - last)), min(last, broad)
        if not 0 < low <= high <= n:
            raise ValueError("Unexpected feasible interval")
        feasible.append([low, high])
        denominators.append(n)
    (p_lo, p_hi), (g_lo, g_hi) = np.array(feasible) / np.array(denominators)[:, None]
    return {
        "fifth_interval_counts": feasible,
        "yield_difference": [g_lo - p_hi, g_hi - p_lo],
        "yield_ratio": [g_lo / p_hi, g_hi / p_lo],
    }


def evaluate():
    out = {}
    for held in TRIALS:
        (train,) = [s for s in TRIALS if s != held]
        groups = json.loads((ROOT / "sources" / f"{held}.json").read_text())["arms"]
        truth = probabilities(source(held)[0])
        counts, _ = source(train)
        estimates = {
            "source_arms": probabilities(counts),
            "pooled": np.tile(probabilities(counts.sum(axis=0, keepdims=True)), (2, 1)),
            **{v: forecast(held, train, v) for v in ("primary", "challenger")},
        }
        out[held] = {
            "observed_arm_mass": truth.tolist(),
            "observed_drug_minus_placebo": contrasts(truth),
            "forecasts": {k: score(v, truth) for k, v in estimates.items()},
            "alzheimer_including_mixed": broad_bounds(held, groups),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record(ROOT / "results.json", evaluate(), p.parse_args().write)
