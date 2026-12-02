"""Reproduce the held-donor models and audit the previously frozen drug ranking."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

HERE = Path(__file__).resolve().parent
ASSAYS = ("calcium", "ros")
SEED = 39438515


def train_predict(x, y, test_x):
    """Fit on training donors only. Return mean and alpha=1 ridge predictions."""
    center = x.mean()
    scale = x.std()
    if scale == 0:
        return y.mean(), y.mean()
    z = (x - center) / scale
    slope = np.dot(z, y - y.mean()) / (np.dot(z, z) + 1)
    return y.mean(), y.mean() + slope * (test_x - center) / scale


def fit_assay(rows, assay, draws):
    x = np.array([float(row[f"{assay}_1h"]) for row in rows])
    y = np.array([float(row[f"{assay}_24h"]) for row in rows])
    forecasts = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        forecasts.append(train_predict(x[keep], y[keep], x[i]))
    mean, ridge = np.array(forecasts).T
    loss = {"zero": abs(y), "mean": abs(y - mean), "ridge": abs(y - ridge)}
    gain = loss["mean"] - loss["ridge"]
    reductions = int((y < 0).sum())
    sign_p = binomtest(reductions, int((y != 0).sum())).pvalue
    summary = {
        "n": len(y),
        "reductions_24h": reductions,
        "p_sign_two_sided": sign_p,
        "means_pct": {"1h": x.mean(), "24h": y.mean()},
        "range_24h_pct": [y.min(), y.max()],
        "mae_percentage_points": {k: v.mean() for k, v in loss.items()},
        "spearman_ridge_vs_observed": spearmanr(ridge, y).statistic,
        # With leave-one-out, the mean prediction decreases algebraically with y.
        "spearman_loo_mean_vs_observed": spearmanr(mean, y).statistic,
        "mean_minus_ridge_mae": gain.mean(),
        "paired_95pct_interval_conditional_on_fits": np.quantile(
            gain[draws].mean(axis=1), [0.025, 0.975]
        ).tolist(),
    }
    predictions = [
        [row["donor"], assay, x[i], y[i], mean[i], ridge[i]]
        for i, row in enumerate(rows)
    ]
    return summary, predictions


def frozen_ranks():
    # Match the catalog salt IDs from the frozen parent-structure mapping.
    compounds = {
        "memantine": "19982-08-2",
        "donepezil": "120011-70-3",
        "galantamine": "357-70-0",
        "rivastigmine": "123441-03-2",
        "efavirenz": "154598-52-4",
    }
    source = HERE.parent / "drug_screen/results/held_out_predictions.csv"
    with source.open() as stream:
        entries = list(csv.DictReader(stream))
    result = {}
    for name, cas in compounds.items():
        matches = [r for r in entries if r["cas"] == cas]
        if not matches:
            result[name] = {"assayed": False}
            continue
        (compound,) = matches
        fold = [r for r in entries if r["fold"] == compound["fold"]]
        ranks = {
            model: sorted(fold, key=lambda r: -float(r[model])).index(compound) + 1
            for model in ("network", "neighbor", "ridge")
        }
        result[name] = {
            "compound": compound["name"],
            "cas": cas,
            "assayed": True,
            "ranks": ranks,
            "fold": int(compound["fold"]),
            "fold_size": len(fold),
            "hit": compound["hit"] == "True",
            "selected": compound["network_selected"] == "True",
            "mean_tau_z": float(compound["mean_tau"]),
            "worst_tau_z": float(compound["worst_tau"]),
            "mean_atp_z": float(compound["mean_viability"]),
            "worst_atp_z": float(compound["worst_viability"]),
        }
    return result


def main():
    with (HERE / "donors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len({r["donor"] for r in rows}) != len(rows):
        raise ValueError("A donor must appear once")
    draws = np.random.default_rng(SEED).integers(len(rows), size=(50000, len(rows)))
    results = {}
    predictions = []
    for assay in ASSAYS:
        results[assay], held_out = fit_assay(rows, assay, draws)
        predictions.extend(held_out)
    adjusted = 0.0
    for i, key in enumerate(
        sorted(ASSAYS, key=lambda k: results[k]["p_sign_two_sided"])
    ):
        adjusted = max(adjusted, (len(ASSAYS) - i) * results[key]["p_sign_two_sided"])
        results[key]["p_sign_holm"] = min(1.0, adjusted)
    results["both_endpoints_pass"] = all(
        results[a]["paired_95pct_interval_conditional_on_fits"][0] > 0 for a in ASSAYS
    )
    results["frozen_tau_screen"] = frozen_ranks()
    (HERE / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    with (HERE / "held_out.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "held_out_donor",
                "assay",
                "observed_1h",
                "observed_24h",
                "training_mean",
                "ridge_24h",
            ]
        )
        for donor, assay, *numbers in predictions:
            writer.writerow([donor, assay, *(f"{v:.6f}" for v in numbers)])


if __name__ == "__main__":
    main()
