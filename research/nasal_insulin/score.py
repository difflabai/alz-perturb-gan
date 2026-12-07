"""Compare locked combination forecasts with the four randomized arm summaries."""

import argparse
import json
import math

import numpy as np
from forecast import ARMS, design, simple
from scipy.stats import t
from source import ROOT, save

CONTRASTS = {
    "insulin_vs_placebo": [-1, 1, 0, 0],
    "empa_vs_placebo": [-1, 0, 1, 0],
    "add_empa_to_insulin": [0, -1, 0, 1],
    "add_insulin_to_empa": [0, 0, -1, 1],
    "both_vs_placebo": [-1, 0, 0, 1],
    "factorial_insulin": [-0.5, 0.5, -0.5, 0.5],
    "factorial_empa": [-0.5, -0.5, 0.5, 0.5],
    "interaction": [1, -1, -1, 1],
}


def contrast(arms, weights):
    means, sd, n = (np.array([arm[k] for arm in arms]) for k in ("mean", "sd", "n"))
    w = np.asarray(weights)
    est = w @ means
    parts = (w * sd) ** 2 / n
    se = math.sqrt(sum(parts))
    df = sum(parts) ** 2 / sum(parts**2 / (n - 1))
    half = t.ppf(0.975, df) * se
    return {
        "estimate": float(est),
        "ci": [float(est - half), float(est + half)],
        "se": se,
        "df": float(df),
    }


def score():
    def read(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    available, reserved, forecasts, source = map(
        read, ("available", "reserved", "forecasts", "development")
    )
    losses = {}
    contrasts = {}
    sensitivity = {}
    for key, record in available.items():
        observed = reserved[key]["arms"]["both"]
        arms = [record["arms"][name] for name in ARMS] + [observed]
        contrasts[key] = {label: contrast(arms, w) for label, w in CONTRASTS.items()}
        for name, q in forecasts[key].items():
            losses.setdefault(name, []).append(
                abs(q - observed["mean"]) / arms[0]["sd"]
            )
        sensitivity[key] = {}
        for subset in ["first_year", *dict.fromkeys(r["measure"] for r in source)]:
            rows = [
                r
                for r in source
                if (
                    r["month"] <= 12
                    if subset == "first_year"
                    else r["measure"] != subset
                )
            ]
            vals = [arm["mean"] for arm in arms[:3]]
            est = simple(
                rows, vals, arms[0]["sd"] / math.sqrt(arms[0]["n"]), record["sign"]
            )
            sensitivity[key][subset] = {
                k: vals[0] + record["sign"] * v
                for k, v in est.items()
                if k in ("ridge", "conditional_median")
            }
    mae = {name: float(np.mean(e)) for name, e in losses.items()}
    reference_methods = (
        "additive",
        "best_single",
        "placebo",
        "mean_single",
        "conditional_median",
        "ridge",
    )
    best = min(mae[name] for name in reference_methods)
    signs = {
        key: bool(
            np.sign(
                forecasts[key]["primary_3000"]
                - available[key]["arms"]["insulin"]["mean"]
            )
            == np.sign(contrasts[key]["add_empa_to_insulin"]["estimate"])
        )
        for key in available
    }
    _, _, g = design(source)
    return {
        "source_rows_by_condition": np.bincount(g).tolist(),
        "native_scale_contrasts": contrasts,
        "errors_in_placebo_sd": losses,
        "mean_error": mae,
        "signs_correct": signs,
        "advances": bool(mae["primary_3000"] <= 0.9 * best and all(signs.values())),
        "simple_sensitivity": sensitivity,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    save("results.json", score(), p.parse_args().write)
    print("Verified combination contrasts, scores, decision and source sensitivity")
