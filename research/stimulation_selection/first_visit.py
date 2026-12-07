"""Bound the slow-only offer rule over eight first visits per condition."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
PERIODS = ["bilateral", "unilateral", "sham"]


def extremes(values):
    n = len(values)
    slots = np.repeat(np.arange(3), n // 3)
    results = []
    for maximize in (False, True):
        people, chosen = linear_sum_assignment(values[:, slots], maximize=maximize)
        assignment = slots[chosen]
        assert np.array_equal(people, np.arange(n))
        results.append(
            {
                "sum": int(values[people, assignment].sum()),
                "first_period_by_workbook_id": [PERIODS[i] for i in assignment],
            }
        )
    # Stable classifications contribute the same under all assignments. Enumerate
    # only the changing rows, allowing stable rows to fill every remaining slot.
    ambiguous = np.ptp(values, axis=1) > 0
    fixed = int(values[~ambiguous, 0].sum())
    feasible = []
    for order in itertools.product(range(3), repeat=int(ambiguous.sum())):
        if max(np.bincount(np.asarray(order, dtype=int), minlength=3)) <= n // 3:
            feasible.append(
                fixed + int(values[ambiguous][np.arange(len(order)), list(order)].sum())
            )
    if [min(feasible), max(feasible)] != [r["sum"] for r in results]:
        raise ValueError("Independent enumeration differs from the assignment bounds")
    return results


def bound():
    r = np.genfromtxt(
        ROOT / "pairs.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
    )
    slow = np.column_stack(
        [
            (r[a] + r[b]) / 2 > 988.15
            for a, b in [("BT1", "BUT1"), ("UT1", "UUT1"), ("ST1", "SUT1")]
        ]
    ).astype(int)
    paired = r["MMSE3"] - r["MMSEB1"] - r["MMSES3"] + r["MMSES1"]
    offers = extremes(slow)
    value = extremes(slow * (paired - 1)[:, None])
    return {
        "offers": offers,
        "net_sum": value,
        "value_range": [v["sum"] / len(r) for v in value],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = bound()
    out = json.dumps(report, indent=2) + "\n"
    file = ROOT / "first_visit.json"
    if args.write:
        file.write_text(out)
    elif file.read_text() != out:
        raise ValueError("Order sensitivity differs from archive")
    print(
        "Offer bounds",
        [r["sum"] for r in report["offers"]],
        "net value bounds",
        report["value_range"],
    )
