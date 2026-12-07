"""Score class-transfer forecasts and fixed-budget ranking against measured EC50s."""

import argparse
import json

import numpy as np
from forecast import ROOT, distributions, rows


def score(predictions, truth):
    out = {}
    for drug, entry in predictions.items():
        y = np.log10(truth[drug])
        for name, forecast in entry["methods"].items():
            out.setdefault(name, []).append(
                [
                    abs(forecast["mean_log10"] - y),
                    abs(forecast["median_log10"] - y),
                    (forecast["p_le_1uM"] - int(y <= 0)) ** 2,
                ]
            )
    return {
        k: dict(
            zip(
                ("mean_mae_log10", "median_mae_log10", "brier_le_1uM"),
                np.mean(v, axis=0).tolist(),
                strict=True,
            )
        )
        for k, v in out.items()
    }


def fractional_top(scores, n=2):
    boundary = sorted(scores.values())[n - 1]
    certain = sum(v < boundary for v in scores.values())
    tied = sum(v == boundary for v in scores.values())
    return {
        k: 1 if v < boundary else (n - certain) / tied if v == boundary else 0
        for k, v in scores.items()
    }


def analyze():
    dev = rows("development.csv")
    truth = {r["name"]: float(r["ec50"]) for r in dev}
    external = {r["name"]: float(r["ec50_uM"]) for r in rows("s2_statins.csv")}
    saved = json.loads((ROOT / "forecasts.json").read_text())["predictions"]
    assert set(external) == set(saved)
    cv = {}
    curves = {}
    for fold in (0, 1, 2):
        test = [r for r in dev if int(r["fold"]) == fold]
        f = distributions(fold, test)
        cv.update(f["predictions"])
        groups = np.array([int(float(r["z_a"]) > f["cutoff"]) for r in test])
        y = np.log10([float(r["ec50"]) for r in test])
        for var in ("primary", "challenger"):
            for step in (750, 1500, 3000):
                means = []
                probs = []
                for seed in (22, 251):
                    with np.load(
                        ROOT / "weights" / f"fold{fold}-{var}-{seed}.npz"
                    ) as w:
                        means.append(w[f"mean_{step}"][groups])
                        probs.append(w[f"submicromolar_{step}"][groups])
                diffs = np.column_stack(
                    (
                        abs(np.mean(means, axis=0) - y),
                        (np.mean(probs, axis=0) - (y <= 0)) ** 2,
                    )
                )
                curves.setdefault(f"{var}_{step}", []).extend(diffs.tolist())
    assert set(cv) == set(truth)
    hits = fractional_top(external)
    rank = {
        m: {k: v["methods"][m]["mean_log10"] for k, v in saved.items()}
        for m in next(iter(saved.values()))["methods"]
    }
    rank["raw_screen_z"] = {k: -v["z_a"] for k, v in saved.items()}
    ranking = {}
    for m, vals in rank.items():
        picks = fractional_top(vals)
        ranking[m] = {
            "selection_weights": picks,
            "two_best_recovered": sum(hits[k] * picks[k] for k in picks),
        }
    return {
        "cross_validation": score(cv, truth),
        "external": score(saved, external),
        "two_slots": ranking,
        "cv_learning": {
            k: dict(
                zip(
                    ("mean_mae_log10", "brier_le_1uM"),
                    np.mean(v, axis=0).tolist(),
                    strict=True,
                )
            )
            for k, v in curves.items()
        },
        "cv_predictions": cv,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    dst = ROOT / "scores.json"
    s = json.dumps(analyze(), allow_nan=False, sort_keys=True, indent=2) + "\n"
    if args.write:
        dst.write_text(s)
    else:
        assert dst.read_text() == s
    print(
        "Verified all whole-compound holdouts, three learning checkpoints and the two-slot ranking."
    )
