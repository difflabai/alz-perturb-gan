"""How many diagnoses matter to the two comparisons that share one placebo group?"""

from __future__ import annotations

import argparse
from itertools import product
from math import comb
from pathlib import Path

import counts
from appraise import arms
from expanded import FOLDER
from registry import check, read_csv, save_csv


def exact(x, n, y, m):
    """Two-sided Fisher probability, ordering on the conditional hypergeometric mass."""
    counts.wilson(x, n)
    counts.wilson(y, m)
    total = x + y
    observed = comb(n, x) * comb(m, y)
    weights = [
        comb(n, i) * comb(m, total - i)
        for i in range(max(0, total - m), min(total, n) + 1)
    ]
    denom = comb(n + m, total)
    check(sum(weights) == denom, "Conditional probabilities")
    return sum(w for w in weights if w <= observed) / denom


def results(folder):
    data = {
        r["endpoint"]: arms(r)
        for r in read_csv(folder / "supplement.csv")
        if r["study"] == "qgst"
    }
    x, n, z, l = data["conversion"]
    y, m, shared, size = data["egb"]
    check((z, l) == (shared, size), "Controls must be the same")
    for a, b, c in product(range(x, -1, -1), range(y, -1, -1), range(z, -1, -1)):
        row = {
            "reclassified": (x - a) + (y - b) + (z - c),
            "qgst": a,
            "n_qgst": n,
            "ginkgo": b,
            "n_ginkgo": m,
            "placebo": c,
            "n_placebo": l,
        }
        for name, i, j in [("qgst", a, n), ("ginkgo", b, m)]:
            gap, lo, hi = counts.difference(i, j, c, l)
            row.update(
                {
                    f"{name}_pp": gap,
                    f"{name}_low": lo,
                    f"{name}_high": hi,
                    f"{name}_fisher": exact(i, j, c, l),
                }
            )
        yield row


def thresholds(rows):
    for method in ("ci", "fisher"):
        for which in ["qgst", "ginkgo", "both"]:
            names = ("qgst", "ginkgo") if which == "both" else (which,)

            def uncertain(row, method=method, names=names):
                if method == "ci":
                    return all(row[k + "_low"] <= 0 <= row[k + "_high"] for k in names)
                return all(row[k + "_fisher"] >= 0.05 for k in names)

            yield method, which, min(r["reclassified"] for r in rows if uncertain(r))


def run(folder):
    rows = list(results(folder))
    save_csv(folder / "diagnoses.csv", rows)
    print(len(rows), "hypothetical or observed threshold configurations")
    for method, comparison, min_change in thresholds(rows):
        print(method, comparison, min_change)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=FOLDER)
    run(p.parse_args().tables)
