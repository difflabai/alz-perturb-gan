"""Audit joint symptom counts and score forecasts from the opposite initiation trial."""

import argparse
import json
from math import hypot, sqrt
from statistics import NormalDist

import numpy as np
from data import ARMS, ROOT, SYMPTOMS, TRIALS, record, trial_data


def union_counts(group):
    # The union of the listed terms is fixed. Non-target terms can cover
    # at most the sum of their margins outside the target union.
    margins = group["terms"]
    union = group["listed_nonserious_any"]
    a, b = [margins[t] for t in SYMPTOMS]
    rest = sum(c for t, c in margins.items() if t not in SYMPTOMS)
    if not max(margins.values()) <= union <= min(group["n"], sum(margins.values())):
        raise ValueError("Infeasible listed-event union")
    return [max(a, b, union - rest), min(a + b, union)]


def wilson(x, n):
    z = NormalDist().inv_cdf(0.975)
    p = x / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def difference_ci(d, p, nd, np_):
    rd, rp = d / nd, p / np_
    dl, du = wilson(d, nd)
    pl, pu = wilson(p, np_)
    return [rd - rp - hypot(rd - dl, pu - rp), rd - rp + hypot(du - rd, rp - pl)]


def forecasts(trial):
    n, y, digest = trial_data(trial)
    rates = (y / n).reshape(2, 2)
    pooled = y.reshape(2, 2).sum(0) / n.reshape(2, 2).sum(0)
    out = {"training_frequencies": rates, "pooled_arms": np.tile(pooled, (2, 1))}
    for model in ("primary", "challenger"):
        margins = []
        for seed in (22, 251):
            fit = json.loads(
                (ROOT / "fits" / f"{trial}-{model}-{seed}.json").read_text()
            )
            if (
                fit["trial"],
                fit["variant"],
                fit["seed"],
                fit["source_sha256"],
                fit["draws"],
            ) != (trial, model, seed, digest, 4096):
                raise ValueError("Wrong training provenance")
            margins.append(np.asarray(fit["symptom_draws"]).reshape(2, 2) / 4096)
        out[model] = np.mean(margins, axis=0)
    return out


def evaluate():
    reports = {}
    trials = list(TRIALS)
    for source, held in (trials, trials[::-1]):
        data = json.loads((ROOT / "sources" / f"{held}.json").read_text())["arms"]
        train = json.loads((ROOT / "sources" / f"{source}.json").read_text())["arms"]
        n = np.array([data[a]["n"] for a in ARMS])
        counts = np.array([union_counts(data[a]) for a in ARMS])
        bounds = counts / n[:, None]
        differences = [
            int(d) / n[1] - int(p) / n[0]
            for d, p in [(counts[1, 0], counts[0, 1]), (counts[1, 1], counts[0, 0])]
        ]
        cis = [
            difference_ci(d, p, *n[::-1])
            for d in range(counts[1, 0], counts[1, 1] + 1)
            for p in range(counts[0, 0], counts[0, 1] + 1)
        ]
        observed = np.array(
            [[data[a]["terms"][t] / data[a]["n"] for t in SYMPTOMS] for a in ARMS]
        )
        scores = {}
        for name, rates in forecasts(source).items():
            brier = observed * (1 - rates) ** 2 + (1 - observed) * rates**2
            assumed = 1 - np.prod(1 - rates, axis=1)
            scores[name] = {
                "margins": rates.tolist(),
                "marginal_brier": float((n[:, None] * brier).sum() / (2 * n.sum())),
                "compatible_union_risk": np.column_stack(
                    [rates.max(axis=1), np.minimum(1, rates.sum(axis=1))]
                ).tolist(),
                "independence_union_risk": assumed.tolist(),
                "independence_union_error_predicted_minus_observed": (
                    assumed[:, None] - bounds[:, ::-1]
                ).tolist(),
            }
        mid = np.array([np.mean(union_counts(train[a])) / train[a]["n"] for a in ARMS])
        reports[held] = {
            "trained_in": source,
            "n": n.tolist(),
            "union_counts": counts.tolist(),
            "union_risk_difference_drug_minus_placebo": differences,
            "union_score_interval_envelope": [
                min(c[0] for c in cis),
                max(c[1] for c in cis),
            ],
            "observed_symptom_rates": observed.tolist(),
            "forecasts": scores,
            "transferred_training_midpoint": mid.tolist(),
            "midpoint_error_predicted_minus_observed": (
                mid[:, None] - bounds[:, ::-1]
            ).tolist(),
        }
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record(ROOT / "results.json", evaluate(), p.parse_args().write)
