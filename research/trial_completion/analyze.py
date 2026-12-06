"""Freeze multivariate source forecasts before evaluating external trial exits."""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from model import ARMS, CATEGORIES, FORMULATION, ROOT, SIZES, counts, run

sys.path.append(str(ROOT.parent))
from dose_retention.evaluate import mover


def save(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def smooth(mass, n):
    return (mass * n + 0.5) / (n + 1.5)


def freeze():
    ns = counts(pd.read_csv(ROOT / "source.csv"))
    n = ns.sum(axis=1, keepdims=True)
    true = ns / n
    forecasts = {
        "observed arms": (ns + 0.5) / (n + 1.5),
        "pooled": np.tile((ns.sum(axis=0) + 0.5) / (n.sum() + 1.5), (2, 1)),
    }
    diagnostics = []
    for size in SIZES:
        for setting in FORMULATION["variants"]:
            draws = []
            for seed in FORMULATION["seeds"]:
                pred = run(size, setting, seed, True)
                draws.append(pred)
                for i, arm in enumerate(ARMS):
                    diagnostics.append(
                        {
                            "size": size,
                            "setting": setting,
                            "seed": seed,
                            "arm": arm,
                            "soft_mean_abs_error": np.abs(
                                np.asarray(pred["soft"])[i] - true[i]
                            ).mean(),
                            "hard_mean_abs_error": np.abs(
                                np.asarray(pred["hard"])[i] - true[i]
                            ).mean(),
                            "draws_outside_unit_cube": pred["outside"][i],
                            "mean_projection_l1": pred["mean_projection_l1"][i],
                            "paired_class_changes": pred["paired_class_changes"],
                            "mean_paired_soft_l1": pred["mean_paired_soft_l1"],
                        }
                    )
            for readout in ["soft", "hard"] if size == "individual" else ["soft"]:
                raw = np.mean([p[readout] for p in draws], axis=0)
                forecasts[f"{size} {readout} {setting}"] = smooth(
                    raw, 4096 * len(draws)
                )
    rows = []
    for name, probs in forecasts.items():
        for arm, values in zip(ARMS, probs):
            rows.append({"method": name, "arm": arm, **dict(zip(CATEGORIES, values))})
    save("forecasts", rows)
    save("source_diagnostics", diagnostics)


def contrast(y, n):
    rates = y / n
    ci = np.array(
        [binomtest(int(a), int(b)).proportion_ci(method="wilson") for a, b in zip(y, n)]
    )
    low, high = mover(np.array([1, -1]), rates, ci)
    return rates[0] - rates[1], low, high


def clinical_rows(study, ns):
    rows = []
    total = ns.sum(axis=1)
    for name, y in zip(
        ("noncompletion", "adverse exit", "other noncompletion"),
        (ns[:, 1:].sum(axis=1), ns[:, 1], ns[:, 2]),
    ):
        difference, low, high = contrast(y, total)
        rows.append(
            {
                "study": study,
                "outcome": name,
                "simpler_events": y[0],
                "simpler_total": total[0],
                "reference_events": y[1],
                "reference_total": total[1],
                "difference": difference,
                "lower95": low,
                "upper95": high,
            }
        )
    return rows


def score():
    clinical = clinical_rows("source", counts(pd.read_csv(ROOT / "source.csv")))
    forecasts = {
        name: g.set_index("arm").loc[list(ARMS), list(CATEGORIES)].to_numpy()
        for name, g in pd.read_csv(ROOT / "forecasts.csv").groupby("method", sort=False)
    }
    scores = []
    tests = []
    for study, group in pd.read_csv(ROOT / "target.csv").groupby("study", sort=False):
        ns = counts(group)
        n = ns.sum(axis=1)
        probs = ns / n[:, None]
        clinical.extend(clinical_rows(study, ns))
        truth = probs[1, 0] - probs[0, 0]
        errors = {}
        for name, q in forecasts.items():
            if (q <= 0).any() or not np.allclose(q.sum(axis=1), 1):
                raise ValueError("Invalid categorical forecast")
            diff = q[1, 0] - q[0, 0]
            errors[name] = 100 * abs(diff - truth)
            scores.append(
                {
                    "study": study,
                    "method": name,
                    "noncompletion_difference": diff,
                    "observed_difference": truth,
                    "difference_error_pp": errors[name],
                    "log_loss": -(probs * np.log(q)).sum(axis=1).mean(),
                }
            )
        for setting in FORMULATION["variants"]:
            name = "group16 soft " + setting
            for reference in [
                "individual hard " + setting,
                "observed arms",
                "pooled",
                "individual soft " + setting,
            ]:
                losses = np.log(forecasts[reference]) - np.log(forecasts[name])
                delta = (probs * losses).sum(axis=1)
                variance = ((losses - delta[:, None]) ** 2 * probs).sum(axis=1)
                half = norm.ppf(0.975) * 0.5 * np.sqrt((variance / (n - 1)).sum())
                mean = delta.mean()
                change = errors[name] - errors[reference]
                tests.append(
                    {
                        "study": study,
                        "method": name,
                        "reference": reference,
                        "error_change_pp": change,
                        "loss_change": mean,
                        "lower95": mean - half,
                        "upper95": mean + half,
                        "passes": bool(change < 0 and mean + half < 0),
                    }
                )
    save("clinical", clinical)
    save("scores", scores)
    save("comparisons", tests)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["freeze", "score"])
    {"freeze": freeze, "score": score}[cli.parse_args().step]()
