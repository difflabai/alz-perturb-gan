"""Score SPRINT treatment forecasts against CRHCP aggregate trial outcomes."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent


def model_contrasts():
    source_hash = hashlib.sha256((ROOT / "development.json").read_bytes()).hexdigest()
    checkpoints = {}
    for variant in ["primary", "challenger"]:
        seeds = []
        for seed in [22, 251]:
            with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as weights:
                assert str(weights["source_sha256"]) == source_hash
                draws = weights["draws"]
                assert draws.shape == (2, 4096, 1) and np.isfinite(draws).all()
                seeds.append(
                    [
                        weights["assignment_750"],
                        weights["assignment_1500"],
                        (draws > 0).mean(axis=(1, 2)),
                    ]
                )
        pooled = np.mean(seeds, axis=0)
        checkpoints[variant] = {}
        for step, (cases, time) in zip([750, 1500, 3000], pooled, strict=True):
            if not 0 < cases < 1 or not 0 < time < 1:
                raise ValueError(f"Undefined assignment odds at {variant}, {step}")
            ratio = (cases / (1 - cases)) / (time / (1 - time))
            checkpoints[variant][str(step)] = {
                "intensive_among_cases": cases,
                "intensive_among_person_years": time,
                "rate_ratio": ratio,
            }
    return checkpoints


def policies(rows, ratios):
    output = {}
    for partition in ["age", "sbp"]:
        high, low = (rows[f"{partition}_{suffix}"] for suffix in ["high", "low"])
        total = sum(row["n"] for row in (high, low))
        assert total == rows["overall"]["n"]
        high_share = high["n"] / total
        assert high_share >= 0.25
        scenarios = {}
        for name, ratio in {"observed": None, **ratios}.items():
            if ratio is None:
                gains = [row["usual"] - row["program"] for row in [high, low]]
            else:
                gains = [
                    row["usual"] - min(1, row["usual"] * ratio) for row in [high, low]
                ]
            universal = high_share * gains[0] + (1 - high_share) * gains[1]
            scenarios[name] = {
                "universal_per_1000": 1000 * universal,
                "random_quarter_per_1000": 250 * universal,
                "priority_quarter_per_1000": 250 * gains[0],
                "priority_minus_random_per_1000": 250 * (gains[0] - universal),
            }
        output[partition] = {"upper_stratum_share": high_share, "allocation": scenarios}
    return output


def score():
    checkpoints = model_contrasts()
    source = json.loads((ROOT / "development.json").read_text())
    intensive, standard = source["intensive"], source["standard"]
    rr = (intensive["cases"] / intensive["person_years"]) / (
        standard["cases"] / standard["person_years"]
    )
    ratios = {name: curve["3000"]["rate_ratio"] for name, curve in checkpoints.items()}
    comparators = {
        "usual_only": 1.0,
        "empirical": rr,
        "half_log_effect": math.sqrt(rr),
        "published_hr": source["hazard_ratio"],
    }
    ratios.update(comparators)
    rows = {}
    with (ROOT / "crhcp.csv").open() as f:
        for row in csv.DictReader(f):
            counts = [
                int(row[key])
                for key in [
                    "cases_program",
                    "assessed_program",
                    "cases_usual",
                    "assessed_usual",
                ]
            ]
            t, nt, c, nc = counts
            rows[row["group"]] = {
                "n": nt + nc,
                "counts": counts,
                "usual": c / nc,
                "program": t / nt,
            }
    for part in ("age", "sbp"):
        sums = np.add(rows[part + "_high"]["counts"], rows[part + "_low"]["counts"])
        assert np.array_equal(sums, rows["overall"]["counts"])
    results = {}
    for method, ratio in ratios.items():
        forecast = {name: min(1, row["usual"] * ratio) for name, row in rows.items()}
        errors = {
            name: 1000 * abs(p - rows[name]["program"]) for name, p in forecast.items()
        }
        results[method] = {
            "ratio": ratio,
            "forecast": forecast,
            "absolute_errors_per_1000": errors,
            "subgroup_mae_per_1000": mean(
                e for name, e in errors.items() if name != "overall"
            ),
            "four_year_risk_using_proportional_hazards": 1
            - (1 - rows["overall"]["usual"]) ** ratio,
            "seven_year_forecast": min(1, 0.1055 * ratio),
        }
    primary = results["primary"]
    advances = all(
        results[key]["absolute_errors_per_1000"]["overall"]
        - primary["absolute_errors_per_1000"]["overall"]
        >= 1
        and results[key]["subgroup_mae_per_1000"] - primary["subgroup_mae_per_1000"]
        >= 1
        for key in comparators
    )
    return {
        "checkpoints": checkpoints,
        "observations": rows,
        "methods": results,
        "seven_year_reported": {"program": 0.0885, "usual": 0.1055},
        "policies": policies(rows, {"primary": ratios["primary"], "empirical": rr}),
        "primary_advances": advances,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    output = json.dumps(score(), indent=2, allow_nan=False) + "\n"
    path = ROOT / "results.json"
    if args.write:
        path.write_text(output)
    elif path.read_text() != output:
        raise ValueError("Calculated treatment comparisons differ")
    print(
        "Verified forecasts, checkpoint curves, external scores and fixed-capacity allocations"
    )
