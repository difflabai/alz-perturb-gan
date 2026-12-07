"""Check fold isolation and recompute scores from plotted concentrations."""

import json
from statistics import linear_regression, mean, median

import numpy as np
from predict import forecast
from source import ROOT
from study import panel_rows


def verify():
    predictions = json.loads((ROOT / "predictions.json").read_text())["held_out"]
    results = json.loads((ROOT / "results.json").read_text())
    for panel in ["c", "d"]:
        rows = panel_rows(panel)
        estimates = {p["mark"]: p for p in predictions[panel]}
        errors = {method: [] for method in results[panel]["held_out"]}
        for fold in range(5):
            test = [r for r in rows if r["fold"] == fold]
            train = [r for r in rows if r["fold"] != fold]
            masked = [dict(r, y=None) if r["fold"] == fold else r for r in rows]
            pred = forecast(panel, masked, fold, [r["x"] for r in test])
            line = linear_regression([r["x"] for r in train], [r["y"] for r in train])
            for r, p in zip(test, pred, strict=True):
                if estimates[r["mark"]] != {
                    "mark": r["mark"],
                    "fold": fold,
                    "forecast": p,
                }:
                    raise ValueError("Masked held-out outcome changed a forecast")
                simple = {
                    "median": median(i["y"] for i in train),
                    "constant_ratio": r["x"] + median(i["y"] - i["x"] for i in train),
                    "log_linear": line.slope * r["x"] + line.intercept,
                }
                if any(abs(p[k] - v) > 1e-8 for k, v in simple.items()):
                    raise ValueError("Independent baseline differs")
                for k, value in p.items():
                    errors[k].append(abs(r["y"] - value))
        for k, values in errors.items():
            result = results[panel]["held_out"][k]
            if (
                abs(mean(values) - result["log10_mae"]) > 5.1e-7
                or sum(e > np.log10(2) for e in values) != result["over_twofold"]
            ):
                raise ValueError("Independent mean error or twofold counts differ")
    # These counts can be inspected directly in the original scatterplot.
    if [v["above_3_3_ng_ml"] for v in results["bands"]] != [0, 12, 2]:
        raise ValueError("Recovered threshold counts differ from the source figure")
    if len(list((ROOT / "fits").glob("*.json"))) != 40:
        raise ValueError("Incomplete fit archive")
    print("Verified masked forecasts, independent baselines, errors and counts.")


if __name__ == "__main__":
    verify()
