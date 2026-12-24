"""Separate people, events, overlap and incomplete follow-up in the second search."""

from __future__ import annotations

import argparse
from math import erfc, hypot, sqrt
from pathlib import Path

import counts
from appraise import arms, index
from expanded import FOLDER
from extract import tsv
from registry import check, read_csv, save_csv
from verify import unique

TABLE3 = "https://academic.oup.com/view-large/568635817"
ERRATUM = "https://doi.org/10.1002/trc2.12266"
CONFERENCE = "https://publications.ersnet.org/content/erj/68/suppl70/oa1294"


def source(ref, locator):
    if locator == "Table 3":
        return TABLE3
    if locator == "Conference abstract":
        return CONFERENCE
    if locator == "Corrected Table 2":
        return ERRATUM
    if locator == "Abstract":
        return f"https://pubmed.ncbi.nlm.nih.gov/{ref['pmid']}/"
    check(
        locator in ("Safety table", "Safety text", "Figure 2B text", "Fracture results")
        and ref["pmc"],
        "Source required",
    )
    return f"https://pmc.ncbi.nlm.nih.gov/articles/{ref['pmc']}/"


def add_counts(folder):
    refs = unique(read_csv(folder / "papers.csv"), "study")
    mapping = unique(tsv("extension/sources.tsv"), "study")
    rows = []
    for r in tsv("extension/supplement.tsv"):
        label = r["study"]
        rows.append(
            {
                "area": mapping[label]["area"],
                **r,
                "comparator": "Standard steroids" if label == "cortico" else "Placebo",
                **counts.risk(*arms(r)),
                "source": source(refs[label], r["locator"]),
            }
        )
    check(
        len({(r["study"], r["endpoint"]) for r in rows}) == len(rows),
        "Repeated paper entry",
    )
    save_csv(folder / "supplement.csv", rows)
    return {(r["study"], r["endpoint"]): r for r in rows}


def union_count(a, b, n):
    # Without subject identifiers the two types may entirely overlap or never overlap.
    counts.wilson(a, n)
    counts.wilson(b, n)
    return max(a, b), min(a + b, n)


def overlap(first, second, n_random, m_random):
    x, n, y, m = first
    a, p, b, q = second
    check((n, m) == (p, q), "Incompatible samples")
    lx, hx = union_count(x, a, n)
    ly, hy = union_count(y, b, m)
    counts.wilson(n, n_random)
    counts.wilson(m, m_random)
    hx += n_random - n
    hy += m_random - m
    return {
        "treated_min": lx,
        "treated_max": hx,
        "n_treated": n_random,
        "control_min": ly,
        "control_max": hy,
        "n_control": m_random,
        "min_pp": 100 * (lx / n_random - hy / m_random),
        "max_pp": 100 * (hx / n_random - ly / m_random),
    }


def rounding_test(r):
    # Independent arms, changes in percentage units, plug-in normal check.
    # Compare the largest |T| consistent with the displayed rounding with 1.96.
    check(
        r["dispersion"] == "Standard Deviation"
        and r["statistic"] == "MEAN"
        and r["measure"] == "percent"
        and r["reported_p"] == "<0.05",
        "Review test description",
    )
    a, b = (float(r[x]) for x in ("treated", "control"))
    d, e = (float(r[x]) for x in ("treated_spread", "control_spread"))
    n, m = (int(r[x]) for x in ("n_treated", "n_control"))
    check(min(d, e) > 0.05 and min(n, m) > 1, "Invalid spreads")
    se = hypot(d / sqrt(n), e / sqrt(m))
    upper = (abs(a - b) + 0.01) / hypot((d - 0.05) / sqrt(n), (e - 0.05) / sqrt(m))
    return {
        "endpoint": r["endpoint"],
        "difference": a - b,
        "se": se,
        "approx_p": erfc(abs(a - b) / se / sqrt(2)),
        "max_abs_t_rounded": upper,
        "registry_p": r["reported_p"],
    }


def leep(records, extra):
    # Event totals in the registry are consistent with the patient counts (per severity).
    for k in ("moderate", "severe"):
        r = records["leep", k]
        check(
            r["measure"] == "events" and not r["difference_pp"],
            "Event totals are not risk numerators",
        )
        x, n, y, m = arms(extra["leep", k])
        u, p, v, q = arms(r)
        check(
            (n, m) == (p, q) and x <= u and y <= v,
            "Check denominators and repeated flares",
        )
    mod = arms(extra["leep", "moderate"])
    sev = arms(extra["leep", "severe"])
    _, n, _, m = arms(records["leep", "incomplete"])
    return [
        {"population": key, **overlap(mod, sev, a, b)}
        for key, a, b in (("followed", mod[1], mod[3]), ("randomized", n, m))
    ]


def stress_tests(records, extra):
    # Alternative assignments are hypothetical, distinct from the observed counts.
    x, n, y, m = arms(extra["ecko", "clinical"])
    yield dict(
        study="ecko",
        assumption="One additional treated woman with a fracture",
        **counts.risk(x + 1, n, y, m),
    )
    # Corrected Table 2 gives the same conversion counts among protocol completers.
    # Use them as the known part of the randomized cohort. Allow all others either outcome.
    for key, name, ncomplete, ntotal in (
        ("conversion", "QGST", 165, 175),
        ("egb", "Ginkgo", 98, 105),
    ):
        x, n, y, m = arms(extra["qgst", key])
        check(n == ntotal - 1 and m == 70 and ncomplete < n, "Review flow")
        lo, hi = counts.bounds(x, ncomplete, y, 69, ntotal, 70)
        for which, a, b, bound in (
            ("all missed treated cases only", x + ntotal - ncomplete, y, hi),
            ("all missed placebo cases only", x, y + 1, lo),
        ):
            r = counts.risk(a, ntotal, b, 70)
            check(abs(r["difference_pp"] - bound) < 1e-10, "Completion mismatch")
            yield dict(study="qgst", assumption=f"{name} vs placebo with {which}", **r)
    # Both experimental groups shared one placebo group.
    a, n, y, m = arms(extra["qgst", "conversion"])
    b, p, v, q = arms(extra["qgst", "egb"])
    check((y, m) == (v, q), "Placebo discrepancy")
    yield dict(
        study="qgst",
        assumption="Direct observed QGST vs ginkgo",
        **counts.risk(a, n, b, p),
    )
    # Use the randomized denominators, even when the acute cure set is smaller.
    x, n, y, m = arms(records["amox", "cure"])
    _, a, _, b = arms(records["amox", "incomplete"])
    yield dict(
        study="amox",
        assumption="All excluded placebo participants cured only",
        **counts.risk(x, a, y + b - m, b),
    )
    yield dict(
        study="amox",
        assumption="All excluded treated participants cured only",
        **counts.risk(x + a - n, a, y, b),
    )


def run(folder):
    new = add_counts(folder)
    data = index(read_csv(folder / "records.csv"))
    save_csv(folder / "overlap.csv", leep(data, new))
    save_csv(
        folder / "density.csv",
        [rounding_test(data["ecko", k]) for k in ("spine", "hip")],
    )
    save_csv(folder / "sensitivity.csv", list(stress_tests(data, new)))
    print(len(new), "supplementary comparisons of people with events")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=FOLDER)
    run(p.parse_args().tables)
