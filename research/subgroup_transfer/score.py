"""Replay the four source models, then score subgroup risks in the external trial."""

import csv
from statistics import mean

from model import FORMULATION, ROOT, run


def read_rows(filename):
    with (ROOT / filename).open() as stream:
        return list(csv.DictReader(stream))


def write_rows(filename, rows):
    with (ROOT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def external_risk(row):
    if row["km_percent"]:
        if row["total"] or row["events"]:
            raise ValueError("Use only the published Kaplan–Meier estimate")
        p = float(row["km_percent"]) / 100
    else:
        p = int(row["events"]) / int(row["total"])
    if not 0 <= p <= 1:
        raise ValueError("Invalid external event probability")
    return p


def source_forecasts():
    source = read_rows("development.csv")
    groups = {
        (r["subgroup"], r["arm"]): int(r["events"]) / int(r["total"]) for r in source
    }
    pooled = {}
    for arm in ("active", "comparator"):
        cells = [r for r in source if r["arm"] == arm]
        pooled[arm] = sum(int(r["events"]) for r in cells) / sum(
            int(r["total"]) for r in cells
        )
    predictions = {"pooled": {k: pooled[k[1]] for k in groups}, "subgroup": groups}
    no_effect = {}
    for group, arm in groups:
        cells = [r for r in source if r["subgroup"] == group]
        no_effect[group, arm] = sum(int(r["events"]) for r in cells) / sum(
            int(r["total"]) for r in cells
        )
    predictions["no_effect"] = no_effect
    for variant in FORMULATION["variants"]:
        fits = [run(variant, seed, replay=True) for seed in FORMULATION["seeds"]]
        predictions[variant] = {k: mean(f[k] for f in fits) for k in groups}
    return predictions


def main():
    forecasts = source_forecasts()
    external = read_rows("evaluation.csv")
    observed = {(r["subgroup"], r["arm"]): external_risk(r) for r in external}
    groups = list(dict.fromkeys(r["subgroup"] for r in external))
    keys = {(g, a) for g in groups for a in ("active", "comparator")}
    if (
        len(observed) != len(external)
        or set(observed) != keys
        or any(set(p) != keys for p in forecasts.values())
    ):
        raise ValueError(
            "External and development labels must identify the same unique cells"
        )
    results, scores = [], []
    for method, prediction in forecasts.items():
        risk_errors = [abs(prediction[k] - observed[k]) for k in observed]
        delta_errors = []
        for g in groups:
            a, c = (g, "active"), (g, "comparator")
            delta = prediction[a] - prediction[c]
            actual = observed[a] - observed[c]
            delta_errors.append(abs(delta - actual))
            results.append(
                {
                    "method": method,
                    "subgroup": g,
                    "predicted_active_pct": f"{100 * prediction[a]:.5f}",
                    "observed_active_pct": f"{100 * observed[a]:.5f}",
                    "predicted_comparator_pct": f"{100 * prediction[c]:.5f}",
                    "observed_comparator_pct": f"{100 * observed[c]:.5f}",
                    "predicted_difference_pp": f"{100 * delta:.5f}",
                    "observed_difference_pp": f"{100 * actual:.5f}",
                }
            )
        scores.append(
            {
                "method": method,
                "contrast_mae_pp": f"{100 * mean(delta_errors):.5f}",
                "arm_risk_mae_pp": f"{100 * mean(risk_errors):.5f}",
            }
        )
    write_rows("predictions.csv", results)
    write_rows("errors.csv", scores)


if __name__ == "__main__":
    main()
