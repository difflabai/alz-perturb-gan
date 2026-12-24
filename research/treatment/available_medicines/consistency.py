"""Replay numeric checks on selected aggregate cells, with optional direct NLM XML extraction."""

from __future__ import annotations

import argparse
from itertools import combinations
from math import sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import crosscheck
from appraise import arms, index
from counts import Z
from documents import article_id
from expanded import FOLDER
from extract import tsv
from registry import check, read_csv, save_csv


def fetch(cache, folder):
    pmcs = {r["study"]: r["pmc"] for r in read_csv(folder / "papers.csv")}
    pmcs["qgst_corr"] = "PMC9288847"
    docs = {}
    rows = []
    for req in tsv("extension/numeric.tsv"):
        k = req["study"]
        tag = pmcs[k]
        if tag not in docs:
            root = ET.parse(cache / (tag + ".xml")).getroot()
            check(article_id(root) == tag[3:], "Incorrect manuscript")
            docs[tag] = root
        v = crosscheck.cells(
            docs[tag],
            req["table"],
            int(req["row"]),
            list(map(int, req["columns"].split())),
        )
        check(all(v), "Check selected cells")
        rows.append(
            {**req, "pmc": tag, "values": " / ".join(crosscheck.fmt(x) for x in v)}
        )
    save_csv(folder / "numeric.csv", rows)


def anova(n, means, sd, precision):
    """Ordinary one-way F, with bounds allowing last-place rounding of all SDs and means."""
    k = len(n)
    total = sum(n)
    check(
        k == len(means) == len(sd)
        and k >= 2
        and min(n) > 1
        and min(sd) > precision >= 0,
        "ANOVA inputs",
    )

    # The pairwise representation gives valid, possibly loose, simultaneous bounds.
    def stat(delta):
        between = sum(
            n[i] * n[j] * max(0, abs(means[i] - means[j]) + 2 * delta) ** 2
            for i, j in combinations(range(k), 2)
        )
        within = sum(
            (size - 1) * (s - delta) ** 2 for size, s in zip(n, sd, strict=True)
        )
        return (between / (total * (k - 1))) / (within / (total - k))

    return stat(0), stat(-precision), stat(precision)


def interaction_min_f(a, b, error=0.005):
    """Conditional on marginal Wald intervals for the *same* one-df additive contrast."""
    for x, lo, hi in [a, b]:
        check(
            lo < x < hi and abs(lo + hi - 2 * x) < 1e-6,
            "Need symmetric change intervals",
        )
    # Cauchy-Schwarz gives se(a-b) <= se(a) + se(b), even for paired estimates.
    half = (a[2] - a[1] + b[2] - b[1]) / 2
    max_se = (half + 2 * error) / Z
    gap = max(0, abs(a[0] - b[0]) - 2 * error)
    return (gap / max_se) ** 2


def changes(n, start, end, rho):
    """Explore unknown within-person correlation for a two-arm difference of changes."""
    check(
        -1 <= rho <= 1 and len(start) == len(end) == len(n) == 2 and min(n) > 1,
        "Correlation or size",
    )
    v = sum(
        (a[1] ** 2 + b[1] ** 2 - 2 * rho * a[1] * b[1]) / c
        for a, b, c in zip(start, end, n, strict=True)
    )
    diff = (end[0][0] - start[0][0]) - (end[1][0] - start[1][0])
    return {
        "assumed_r": rho,
        "change_gap": diff,
        "standard_error": sqrt(v),
        "lower": diff - Z * sqrt(v),
        "upper": diff + Z * sqrt(v),
    }


def crude_continuous(label, first, second):
    """Unadjusted description, independent group means and a normal approximation."""
    a, sa, n = first
    b, sb, m = second
    check(n > 1 and m > 1 and min(sa, sb) >= 0, "Invalid groups")
    se = sqrt(sa**2 / n + sb**2 / m)
    return {
        "comparison": label,
        "active_mean": a,
        "active_sd": sa,
        "n_active": n,
        "placebo_mean": b,
        "placebo_sd": sb,
        "n_placebo": m,
        "gap": a - b,
        "se": se,
        "lower": a - b - Z * se,
        "upper": a - b + Z * se,
    }


def resveratrol(folder):
    r = index(read_csv(folder / "records.csv"))["resveratrol", "adl"]
    check(
        r["dispersion"] == "Standard Deviation" and r["statistic"] == "MEAN",
        "Verify spreads",
    )

    def decline(key):
        # Positive entries in this registry correspond to decline in the source manuscript.
        return -float(r[key]), float(r[key + "_spread"]), int(r["n_" + key])

    yield crude_continuous(
        "US change at 52 weeks", decline("treated"), decline("control")
    )
    # PMC8571425 reports 15 assigned per arm. This check assumes all 30 provided end scores.
    yield crude_continuous(
        "Trans-resveratrol final score at 52 weeks", (56.1, 11.3, 15), (50.2, 12.2, 15)
    )


def calc(cells, folder):
    save_csv(folder / "resveratrol.csv", list(resveratrol(folder)))
    results = []
    for ep in ("cognition", "daily", "frontal"):
        a, b, stat, p = cells["roti", ep]
        f = stat[-1]
        bound = interaction_min_f(a, b)
        results.append(
            {
                "endpoint": ep,
                "contrast": a[0] - b[0],
                "min_f": bound,
                "displayed_f": f,
                "displayed_p": p[0],
                "consistent_with_bound": int(f + 0.005 >= bound),
            }
        )
    save_csv(folder / "rotigotine.csv", results)

    n = [int(v[0]) for v in cells["biotic", "participants"]]
    out = []
    for ep, precision in [("days", 0.05), ("frequency", 0.005)]:
        *values, p = cells["biotic", ep]
        means, sd = zip(*values, strict=True)
        val, lo, hi = anova(n, means, sd, precision)
        out.append(
            {
                "endpoint": ep,
                "df_between": len(n) - 1,
                "df_within": sum(n) - len(n),
                "recalculated_f": val,
                "min_f": lo,
                "max_f": hi,
                "displayed_p": p[0],
            }
        )
    save_csv(folder / "four_groups.csv", out)
    n = [int(v[0]) for v in cells["lion", "participants"]]
    start = cells["lion", "iadl_baseline"]
    end = cells["lion", "iadl"][:2]
    save_csv(
        folder / "mycelium.csv", [changes(n, start, end, r) for r in (0, 0.5, 0.8, 0.9)]
    )


def compare(cells, folder):
    extra = {
        (r["study"], r["endpoint"]): r for r in read_csv(folder / "supplement.csv")
    }
    trial = index(read_csv(folder / "records.csv"))
    check(
        cells["qgst", "conversion_original"] == cells["qgst_corr", "conversion"],
        "Conversion changed",
    )
    check(
        cells["qgst", "daily_original"][:3] == cells["qgst", "recall_original"][:3]
        and cells["qgst_corr", "daily"][:3] != cells["qgst_corr", "recall"][:3],
        "Review erratum",
    )
    check(
        cells["qgst", "daily_original"][-1][0] == -cells["qgst_corr", "daily"][-1][0],
        "Placebo sign",
    )
    risks = cells["qgst_corr", "conversion"]
    totals = [v[-1] for v in cells["qgst_corr", "participants"]]
    for i, key in enumerate(("conversion", "egb")):
        check(
            arms(extra["qgst", key])
            == (risks[i][0], totals[i], risks[2][0], totals[2]),
            "Review denominators",
        )
    check(
        totals[3:] == [165, 98, 69]
        and [v[0] for v in risks[:3]] == [v[0] for v in risks[3:]],
        "Review completers",
    )
    for k, ep in [
        ("nilv", "serious"),
        ("nilv", "death"),
        ("pulse", "drug_ae"),
        ("pulse", "gi"),
        ("pulse", "serious"),
    ]:
        a, b = cells[k, ep]
        n, m = cells[k, "participants"]
        check(arms(extra[k, ep]) == (a[0], n[0], b[0], m[0]), "Check patient counts")
    n, a, m, b, _ = cells["melatonin", "iadl"]
    r = trial["melatonin", "iadl"]
    check(
        [n[0], a[0], m[0], b[0]]
        == [float(r[x]) for x in ("n_treated", "treated", "n_control", "control")],
        "IADL values",
    )
    check(cells["melatonin", "sleep_subset"][-1][0] > 6, "Recheck IADL range")


def run(folder, cache=None):
    if cache:
        fetch(cache, folder)
    raw = read_csv(folder / "numeric.csv")
    spec = tsv("extension/numeric.tsv")
    check([{k: r[k] for k in spec[0]} for r in raw] == spec, "Changed selection")
    cells = {
        (r["study"], r["endpoint"]): [
            list(map(float, x.split("|"))) for x in r["values"].split(" / ")
        ]
        for r in raw
    }
    check(len(cells) == len(raw), "Repeated row")
    compare(cells, folder)
    calc(cells, folder)
    print(len(cells), "rows from", len({r["pmc"] for r in raw}), "source documents")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Re-read NLM XML")
    p.add_argument("--tables", type=Path, default=FOLDER)
    a = p.parse_args()
    run(a.tables, a.cache)
