"""Score held-out concentration predictions and bound counts for overlapping marks."""

import argparse
import json

import numpy as np
from source import ROOT, record
from study import panel_rows


def prediction_scores(preds, rows):
    observed = {row["mark"]: row["y"] for row in rows}
    if len(preds) != len(observed) or set(observed) != {p["mark"] for p in preds}:
        raise ValueError("Prediction membership differs from source marks")
    scores = {}
    for method in preds[0]["forecast"]:
        errors = np.array(
            [abs(p["forecast"][method] - observed[p["mark"]]) for p in preds]
        )
        scores[method] = {
            "log10_mae": round(float(errors.mean()), 6),
            "geometric_mean_fold_error": round(float(10 ** errors.mean()), 4),
            "over_twofold": int((errors > np.log10(2)).sum()),
        }
    return scores


def plasma_bands(marginal, metabolite, x_shift=0, y_shift=0):
    # The printed log10 tick spacing in pixels differs in the two panels.
    cuts = np.log10([1000, 3000])
    groups = np.searchsorted(
        cuts, [r["x"] + x_shift * 3 / 1099 for r in marginal], side="right"
    )
    denominators = np.bincount(groups, minlength=3)
    hidden = 47 - len(marginal)
    high = [r for r in metabolite if r["y"] - y_shift * 1.5 / 898 > np.log10(3.3)]
    hits = np.bincount(
        np.searchsorted(
            cuts, [r["x"] + x_shift * 1.5 / 1340.5 for r in high], side="right"
        ),
        minlength=3,
    )
    out = []
    for name, n, k in zip(
        ["below_1000", "1000_to_below_3000", "at_least_3000"],
        denominators,
        hits,
        strict=True,
    ):
        out.append(
            {
                "plasma_band_ng_ml": name,
                "above_3_3_ng_ml": int(k),
                "people_min": int(n),
                "people_max": int(n + hidden),
                "observed_fraction_range": [
                    round(float(k / (n + hidden)), 4),
                    round(float(k / n), 4),
                ],
            }
        )
    return out


def score():
    predictions = json.loads((ROOT / "predictions.json").read_text())
    output = {}
    for panel, published in [("c", 46), ("d", 17)]:
        rows = panel_rows(panel)
        values = np.array([[r["x"], r["y"]] for r in rows])
        r = float(np.corrcoef(values.T)[0, 1])
        output[panel] = {
            "visible": len(rows),
            "published_detectable": published,
            "pearson_r": round(r, 6),
            "r_squared": round(r * r, 6),
            "held_out": prediction_scores(predictions["held_out"][panel], rows),
        }
    methods = output["c"]["held_out"]
    primary = methods["primary_mapped"]["log10_mae"]
    simplest = min(
        ("median", "constant_ratio", "log_linear", "empirical_kernel"),
        key=lambda m: methods[m]["log10_mae"],
    )
    gap = primary - methods[simplest]["log10_mae"]
    visible, missing = (
        output["c"]["visible"],
        output["c"]["published_detectable"] - output["c"]["visible"],
    )
    output["parent_decision"] = {
        "best_simple": simplest,
        "advance_primary": bool(gap < 0),
        "primary_minus_best_simple_log10_mae": round(gap, 6),
        "missing_marks_required_opposite_mean_gap_fixed_forecasts": round(
            abs(gap) * visible / missing, 6
        ),
    }
    output["bands"] = plasma_bands(panel_rows("a"), panel_rows("d"))
    output["one_pixel_band_sensitivity"] = {
        f"dx{dx}_dy{dy}": plasma_bands(panel_rows("a"), panel_rows("d"), dx, dy)
        for dx in [-1, 1]
        for dy in [-1, 1]
    }
    free_csf_uM = 4.12 / 315.68
    output["median_free_parent_csf_uM"] = round(free_csf_uM, 7)
    points = json.loads((ROOT / "neuron.json").read_text())
    output["cell_medium_matching_free_fraction_percent"] = [
        dict(
            p,
            free_percent_for_equal_concentration=round(
                100 * free_csf_uM / p["nominal_uM"], 4
            ),
        )
        for p in points
    ]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    record("results.json", score(), parser.parse_args().write)
