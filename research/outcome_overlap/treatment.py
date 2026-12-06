"""Recover feasible global-response counts from ordinal summaries and trial flow."""

import csv
import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "clinical_decision_transfer"))
from clinical import difference


def category_totals(row, tolerance):
    pct = [row.improved_pct, row.unchanged_pct, row.worsened_pct]
    ranges = [
        [
            x
            for x in range(row.locf_n + 1)
            if abs(100 * x / row.locf_n - p) <= tolerance + 1e-9
        ]
        for p in pct
    ]
    return [group for group in itertools.product(*ranges) if sum(group) == row.locf_n]


def observed_response(row, tables):
    # Integer counts at each of the seven CIBIC+ levels. Week-24 observed cases
    # are a subset of the LOCF table, with the same rating for these patients.
    r = np.arange(1, 8)
    improved = (r < 4).astype(int)
    n = row.observed_n
    solutions = []
    for total in range(
        math.ceil(n * (row.observed_mean - 0.005)),
        math.floor(n * (row.observed_mean + 0.005)) + 1,
    ):
        lo = math.ceil((n - 1) * (row.observed_sd - 0.005) ** 2 + total**2 / n)
        hi = math.floor((n - 1) * (row.observed_sd + 0.005) ** 2 + total**2 / n)
        for groups in tables:
            constraints = LinearConstraint(
                [np.ones(7), r, r**2, improved, r == 4, r > 4],
                [n, total, lo, 0, 0, 0],
                [n, total, hi, *groups],
            )
            for direction in (-1, 1):
                result = milp(
                    improved * direction,
                    integrality=np.ones(7),
                    bounds=Bounds(np.zeros(7), np.full(7, n)),
                    constraints=constraints,
                    options={"mip_rel_gap": 0.0},
                )
                if result.status == 2:
                    continue
                if not result.success:
                    raise RuntimeError(result.message)
                cells = np.rint(result.x).astype(int)
                measured = constraints.A @ cells
                if np.any(measured < constraints.lb) or np.any(
                    measured > constraints.ub
                ):
                    raise ValueError("Invalid reconstructed ordinal table")
                solutions.append(int(improved @ cells))
    if not solutions:
        raise ValueError("No possible observed-case score distribution")
    return [min(solutions), max(solutions)]


def main():
    data = {}
    with (ROOT / "source_counts.csv").open() as source:
        for raw in csv.DictReader(source):
            values = {k: float(v) if "." in v else int(v) for k, v in raw.items()}
            data[values["dose_mg"]] = SimpleNamespace(**values)
    results = {}
    for dose, row in data.items():
        bands = category_totals(row, 0.15)
        values = [a for a, _, _ in bands]
        results[str(dose)] = {
            "feasible_locf_category_totals_at_0.05pp": category_totals(row, 0.05),
            "feasible_locf_category_totals_at_0.10pp": category_totals(row, 0.10),
            "feasible_locf_category_totals_at_0.15pp": bands,
            "locf_improved_and_completed_bounds": [
                max(0, min(values) + row.completed - row.randomized),
                min(max(values), row.completed),
            ],
            "observed_week24_improved_bounds": observed_response(row, bands),
        }
    hi, lo = data[23], data[10]
    n, m = int(hi.randomized), int(lo.randomized)
    results["contrasts_23_minus_10"] = {
        "ae_discontinuation_difference_and_95ci": difference(
            int(hi.ae_withdrawals), n, int(lo.ae_withdrawals), m
        ),
        "completion_difference_and_95ci": difference(
            int(hi.completed), n, int(lo.completed), m
        ),
        "sib_mean_point_difference": hi.sib_mean_change - lo.sib_mean_change,
        "adl_mean_point_difference": hi.adl_mean_change - lo.adl_mean_change,
    }
    for metric in [
        "locf_improved_and_completed_bounds",
        "observed_week24_improved_bounds",
    ]:
        a, b = results["23"][metric], results["10"][metric]
        results["contrasts_23_minus_10"][metric + "_per_randomized"] = [
            a[0] / n - b[1] / m,
            a[1] / n - b[0] / m,
        ]
    (ROOT / "treatment.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
