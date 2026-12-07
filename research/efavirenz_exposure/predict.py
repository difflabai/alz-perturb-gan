"""Estimate CSF log concentration at a measured plasma log concentration."""

import argparse
import hashlib
import json

import numpy as np
from source import ROOT, record
from study import panel_rows, training


def match_marginals(draws, obs):
    mapped = np.empty_like(draws)
    for i in range(2):
        _, inverse, counts = np.unique(
            draws[:, i], return_inverse=True, return_counts=True
        )
        q = (counts.cumsum() - counts / 2) / len(draws)
        mapped[:, i] = np.sort(obs[:, i])[(len(obs) * q[inverse]).astype(int)]
    return mapped


def local_median(pairs, x):
    logw = -0.5 * ((pairs[:, 0] - x) / 0.25) ** 2
    order = np.argsort(pairs[:, 1], kind="stable")
    cumulative = np.cumsum(np.exp(logw[order] - logw.max()))
    return pairs[order[np.searchsorted(cumulative, cumulative[-1] / 2)], 1]


def forecast(panel, rows, fold, queries):
    ids, obs = training(rows, fold)
    digest = hashlib.sha256(json.dumps([ids, obs.tolist()]).encode()).hexdigest()
    slope, offset = np.polyfit(obs[:, 0], obs[:, 1], 1)
    predictions = [
        {
            "median": np.median(obs[:, 1]),
            "constant_ratio": x + np.median(obs[:, 1] - obs[:, 0]),
            "log_linear": slope * x + offset,
            "empirical_kernel": local_median(obs, x),
        }
        for x in queries
    ]
    for variant in ["primary", "challenger"]:
        seeds = {"raw": [], "mapped": []}
        for seed in [22, 251]:
            name = f"{panel}-{fold}-{variant}-{seed}"
            receipt = json.loads((ROOT / "fits" / (name + ".json")).read_text())
            if receipt["training_rows"] != ids or digest != receipt["training_sha256"]:
                raise ValueError("Training coordinates or membership differ")
            with np.load(
                ROOT / "weights" / (name + ".npz"), allow_pickle=False
            ) as archive:
                draws = archive["draws"]
            for label, sample in [
                ("raw", draws),
                ("mapped", match_marginals(draws, obs)),
            ]:
                seeds[label].append([local_median(sample, x) for x in queries])
        for label, estimates in seeds.items():
            for pred, val in zip(predictions, np.mean(estimates, axis=0), strict=True):
                pred[variant + "_" + label] = val
    return [{k: round(float(v), 9) for k, v in pred.items()} for pred in predictions]


def predict():
    cv = {}
    # Separate published medians; these are aggregate checks at comparable plasma levels.
    cases = {"Best": (2145, 13.9), "Avery": (2170, 18.8)}
    external = {k: [] for k in cases}
    for panel in ["c", "d"]:
        rows = panel_rows(panel)
        marks = []
        for fold in range(5):
            test = [r for r in rows if r["fold"] == fold]
            queries = [r["x"] for r in test]
            if panel == "c":
                queries.extend(np.log10(cases[k][0]) for k in cases)
            preds = forecast(panel, rows, fold, queries)
            marks.extend(
                {"mark": r["mark"], "fold": fold, "forecast": p}
                for r, p in zip(test, preds[: len(test)], strict=True)
            )
            if panel == "c":
                for k, p in zip(cases, preds[len(test) :], strict=True):
                    external[k].append(p)
        cv[panel] = marks
    for k, folds in list(external.items()):
        external[k] = {
            "plasma_ng_ml": cases[k][0],
            "observed_csf_ng_ml": cases[k][1],
            "forecast_ng_ml": {
                m: round(float(10 ** np.mean([p[m] for p in folds])), 6)
                for m in folds[0]
            },
        }
    return {"held_out": cv, "external_medians": external}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record("predictions.json", predict(), p.parse_args().write)
