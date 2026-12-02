"""Evaluate frozen, first-measurement triage against the held-out second measurement."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rank_retests import score as exported_score
from structures import BATCHES, load_panel
from train import random_tail, select_by_fold


def compare(a, b, v, w, held, output, direction):
    first = np.minimum(-2 - a, v + 1)
    x = np.clip(np.column_stack([a, v, first]), -6, 6)
    second = (b < -2) & (w >= -1)
    repeated = (a < -2) & (v >= -1) & second
    fold = held.fold.to_numpy()
    regression = np.full(len(held), np.nan)
    for f in range(5):
        tr, te = fold != f, fold == f
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1))
        model.fit(x[tr], second[tr])
        regression[te] = model.predict_proba(x[te])[:, 1]
    scores = {
        "first_measurement_margin": first,
        "tau_alone": -a,
        "trained_first_measurement": regression,
        "chemistry_network_only": held.network.to_numpy(),
    }
    report = {
        "parents": len(held),
        "second_replicate_positives": int(second.sum()),
        "random_expected_hits": sum(
            10 * float(second[fold == f].mean()) for f in range(5)
        ),
        "methods": {},
    }
    table = held[["cas", "name", "fold"]].assign(second_positive=second)
    for name, score in scores.items():
        ix = select_by_fold(score, fold)
        count = int(second[ix].sum())
        report["methods"][name] = {
            "second_positives_at_50": count,
            "both_replicates_pass_at_50": int(repeated[ix].sum()),
            "per_fold": [int((ix & second & (fold == f)).sum()) for f in range(5)],
            "average_precision": float(average_precision_score(second, score)),
            "random_tail_p": random_tail(fold, second, count),
        }
        table[name] = score
        table[name + "_selected"] = ix
    trained = table.trained_first_measurement_selected.to_numpy()
    report["difference_in_hits_per_50_bootstrap_95"] = {}
    for comparator in ("first_measurement_margin", "tau_alone"):
        other = table[comparator + "_selected"].to_numpy()
        report["difference_in_hits_per_50_bootstrap_95"][comparator] = paired_interval(
            held.group.to_numpy(), fold, second, trained, other
        )
    stem = "retest" if direction == "forward" else "retest_reverse"
    table.to_csv(output / (stem + "_predictions.csv"), float_format="%.9g")
    (output / (stem + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if direction == "forward":
        fit = make_pipeline(StandardScaler(), LogisticRegression(C=1)).fit(x, second)
        scale, lr = fit.steps[0][1], fit.steps[1][1]
        params = {
            "features": ["tau_z", "viability_z", "min(-2-tau_z, viability_z+1)"],
            "training_parents": len(held),
            "feature_clip": [-6, 6],
            "means": scale.mean_.tolist(),
            "scales": scale.scale_.tolist(),
            "coefficients": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0]),
        }
        np.testing.assert_allclose(
            [exported_score(params, t, u) for t, u in zip(a, v)],
            fit.predict_proba(x)[:, 1],
            atol=1e-12,
            rtol=0,
        )
        (output / "retest_model.json").write_text(json.dumps(params, indent=2) + "\n")
    print(direction, json.dumps(report, indent=2))


def paired_interval(groups, folds, positives, trained, comparator):
    rng = np.random.default_rng(9904)
    totals = np.zeros((10000, 4))
    values = np.column_stack(
        [trained & positives, trained, comparator & positives, comparator]
    )
    for f in range(5):
        mask = folds == f
        _, g = np.unique(groups[mask], return_inverse=True)
        n = g.max() + 1
        count = np.zeros((n, 4))
        np.add.at(count, g, values[mask])
        totals += rng.multinomial(n, np.full(n, 1 / n), size=len(totals)) @ count
    valid = (totals[:, 1] > 0) & (totals[:, 3] > 0)
    a, b, c, d = totals[valid].T
    return np.quantile(50 * (a / b - c / d), [0.025, 0.975]).tolist()


def run(workbook, snapshot, output):
    held = pd.read_csv(output / "held_out_predictions.csv", index_col="parent")
    data, _ = load_panel(workbook, snapshot)
    assert data.index.equals(held.index)
    a, b, v, w = data[BATCHES].to_numpy().T
    compare(a, b, v, w, held, output, "forward")
    compare(b, a, w, v, held, output, "reverse")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("workbook", "snapshot", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.workbook, a.snapshot, a.output)
