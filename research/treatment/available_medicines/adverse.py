"""Check adverse event terms using people affected and within-comparison Holm corrections."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import accumulate
from math import comb, isfinite
from pathlib import Path

import appraise
import counts
import expanded
import extract
import registry
from registry import HERE, check, read_csv, save_csv
from verify import unique

DEST = expanded.FOLDER / "tolerability"
KINDS = ("serious", "other")
FLOOR = {"serious": 1, "other": 5}


def fisher(a, n, b, m):
    """Two-sided conditional test. Use exact integer weights even to decide which ties to include."""
    counts.wilson(a, n)
    counts.wilson(b, m)
    if 2 * (a + b) > n + m:
        a, b = n - a, m - b
    k = a + b
    lo, hi = max(0, k - m), min(k, n)
    observed = comb(n, a) * comb(m, b)
    w = comb(n, lo) * comb(m, k - lo)
    mass = tail = 0
    for i in range(lo, hi + 1):
        mass += w
        if w <= observed:
            tail += w
        if i < hi:
            w = w * (n - i) * (k - i) // ((i + 1) * (m - k + i + 1))
    check(mass == comb(n + m, k), "Unexpected test weights")
    return tail / mass


def holm(pvalues):
    """Adjusted P values restored to the original order."""
    check(all(isfinite(x) and 0 <= x <= 1 for x in pvalues), "Invalid probabilities")
    n = len(pvalues)
    indices = sorted(range(n), key=pvalues.__getitem__)
    scaled = (min(1.0, pvalues[i] * (n - k)) for k, i in enumerate(indices))
    adj = [None] * n
    for i, val in zip(indices, accumulate(scaled, max), strict=True):
        adj[i] = val
    return adj


def groups():
    g = extract.tsv("groups.tsv") + extract.tsv("extension/groups.tsv")
    lookup = unique(g, "id")
    check(len(lookup) == 75 and len({r["nct_id"] for r in g}) == 68, "Coverage")
    return lookup


def key(r):
    return r["comparison"], r["kind"], int(r["index"])


def totals(g, study):
    k = g["id"]
    base = {
        "comparison": k,
        "nct_id": g["nct_id"],
        "treated_arm": g.get("drug", g.get("agent")),
        "control_arm": g.get("control", g.get("comparator")),
    }
    if not g["events"]:
        check(k in ("twins", "lungvital"), "Missing safety assignment")
        return base, [], {}
    module = study["resultsSection"]["adverseEventsModule"]
    arms = extract.pair(module["eventGroups"], g["events"])
    if "agent" in g:
        expanded.check_arms(module["eventGroups"], g["events"], k)
    base["threshold_percent"] = module.get("frequencyThreshold", "")
    rows = []
    names = {}
    for kind in KINDS:
        for role, arm in zip(("treated", "control"), arms, strict=True):
            base[kind + "_" + role] = arm[kind + "NumAffected"]
            base[kind + "_n_" + role] = arm[kind + "NumAtRisk"]
            counts.wilson(base[kind + "_" + role], base[kind + "_n_" + role])
        terms = module.get(kind + "Events", [])
        base[kind + "_terms"] = len(terms)
        for i, term in enumerate(terms):
            a, b = extract.by_id(term["stats"], arms)
            row = {"comparison": k, "kind": kind, "index": i}
            for label, v in (("treated", a), ("control", b)):
                row[label] = v["numAffected"]
                row["n_" + label] = v["numAtRisk"]
                row["events_" + label] = v.get("numEvents", "")
            rows.append(row)
            names[key(row)] = term["term"]
    return base, rows, names


def extract_all(trials):
    expected = unique(
        read_csv(HERE / "tables/registry.csv")
        + read_csv(HERE / "tables/additional.csv"),
        "nct_id",
    )
    ledger = {}
    records = []
    names = {}
    for k, r in groups().items():
        name = r["nct_id"]
        study = registry.load(trials, name)
        check(
            all(
                str(value) == expected[name][col]
                for col, value in registry.summary(study).items()
            ),
            "Source changed",
        )
        meta, terms, titles = totals(r, study)
        ledger[k] = meta
        records.extend(terms)
        names.update(titles)
    columns = list(dict.fromkeys(key for x in ledger.values() for key in x))
    return (
        [{col: q.get(col, "") for col in columns} for q in ledger.values()],
        records,
        names,
    )


def validate(rows, groupdata):
    index = {key(r): r for r in rows}
    check(len(index) == len(rows), "Repeated row")
    people = appraise.index(
        read_csv(HERE / "tables/records.csv")
        + read_csv(expanded.FOLDER / "records.csv")
    )
    for item in extract.tsv("extract.tsv"):
        if item["source"] in KINDS:
            previous = people[item["comparison"], item["endpoint"]]
            current = index[item["comparison"], item["source"], int(item["index"])]
            check(
                appraise.arms(previous) == appraise.arms(current),
                "Previously extracted count changed",
            )
    gs = groups()
    defs = unique(groupdata, "comparison")
    check(defs.keys() == gs.keys(), "Group coverage")
    expected = set()
    for k, g in defs.items():
        check(gs[k]["nct_id"] == g["nct_id"], "Study changed")
        check(
            g["treated_arm"] == gs[k].get("agent", gs[k].get("drug"))
            and g["control_arm"] == gs[k].get("comparator", gs[k].get("control")),
            "Unexpected treatment order",
        )
        if not gs[k]["events"]:
            check(
                all(
                    v == ""
                    for field, v in g.items()
                    if field.startswith(("serious_", "other_", "threshold_"))
                ),
                "Unmapped safety",
            )
            continue
        check(0 <= float(g["threshold_percent"]) <= 5, "Reporting threshold")
        if (k, "serious") in people:
            nums = tuple(int(g["serious_" + a]) for a in appraise.FOUR)
            check(
                nums == appraise.arms(people[k, "serious"]),
                "Serious denominators changed",
            )
        for kind in KINDS:
            for side in ("treated", "control"):
                counts.wilson(int(g[kind + "_" + side]), int(g[kind + "_n_" + side]))
            term_count = int(g[kind + "_terms"])
            check(term_count >= 0, "Invalid term count")
            if term_count == 0:
                check(
                    all(
                        int(g[kind + "_" + side]) == 0
                        for side in ("treated", "control")
                    ),
                    "Nonzero category lacks terms",
                )
            expected.update((k, kind, i) for i in range(term_count))
    check(expected == index.keys(), "Term coverage")
    differences = []
    for (k, kind, i), r in index.items():
        mismatch = False
        for side in ("treated", "control"):
            x, n = int(r[side]), int(r["n_" + side])
            counts.wilson(x, n)
            events = r["events_" + side]
            check(
                events == "" or int(events) >= x, "Fewer reported episodes than people"
            )
            check(
                x <= int(defs[k][kind + "_" + side]), "Patients exceed category total"
            )
            mismatch |= n != int(defs[k][kind + "_n_" + side])
        if mismatch:
            differences.append(r)
    return differences


def evaluate(rows):
    tests = []
    by_group = defaultdict(list)
    for r in rows:
        k, t, _ = key(r)
        x, n, y, m = appraise.arms(r)
        p = fisher(x, n, y, m)
        size = 100 * abs(x * m - y * n) >= FLOOR[t] * n * m
        entry = {**r, **counts.risk(x, n, y, m), "p": p, "size": size}
        tests.append(entry)
        by_group[k].append(entry)
    for vs, col in [(tests, "all_holm")] + [
        (g, "pair_holm") for g in by_group.values()
    ]:
        adjusted = holm([w["p"] for w in vs])
        for w, value in zip(vs, adjusted, strict=True):
            w[col] = value
    return tests


def report(row):
    return {
        k: (
            format(v, ".12g")
            if isinstance(v, float)
            else int(v)
            if isinstance(v, bool)
            else v
        )
        for k, v in row.items()
    }


def summary(groupdata, tests):
    by_group = defaultdict(list)
    for r in tests:
        by_group[r["comparison"]].append(r)
    for g in groupdata:
        items = by_group[g["comparison"]]
        yield {
            **g,
            "tests": len(items),
            "zero_both": sum(
                int(v["treated"]) == int(v["control"]) == 0 for v in items
            ),
            "crude_below_05": sum(v["p"] < 0.05 for v in items),
            "pair_below_05": sum(v["pair_holm"] < 0.05 for v in items),
            "all_below_05": sum(v["all_holm"] < 0.05 for v in items),
            "increases": sum(
                v["pair_holm"] < 0.05 and v["size"] and v["difference_pp"] > 0
                for v in items
            ),
            "decreases": sum(
                v["pair_holm"] < 0.05 and v["size"] and v["difference_pp"] < 0
                for v in items
            ),
        }


def alternative(rows, groupdata):
    """Table 2 of the DHA report uses full study arms for two identifiable terms."""
    record = next(g for g in groupdata if g["comparison"] == "dha")
    for r in rows:
        if (
            r["comparison"] == "dha"
            and r["kind"] == "serious"
            and int(r["index"]) in (0, 1)
        ):
            x, n, y, m = appraise.arms(r)
            big = int(record["serious_n_treated"])
            check(
                (n, big, m, int(record["serious_n_control"])) == (214, 238, 164, 164),
                "DHA denominators",
            )
            check(
                (x, y) == ((11, 4) if int(r["index"]) == 0 else (8, 2)),
                "DHA counts differ",
            )
            for source, arm in (("registry", n), ("paper", big)):
                yield report(
                    dict(
                        source=source,
                        index=r["index"],
                        **counts.risk(x, arm, y, m),
                        p=fisher(x, arm, y, m),
                    )
                )


def run(folder, cache=None):
    if cache:
        ledger, records, names = extract_all(cache)
        save_csv(folder / "arms.csv", ledger)
        save_csv(folder / "terms.csv", records)
    else:
        names = {key(r): r["term"] for r in read_csv(DEST / "labels.csv")}
    rows = read_csv(folder / "terms.csv")
    groupdata = read_csv(folder / "arms.csv")
    exceptions = validate(rows, groupdata)
    save_csv(folder / "dha.csv", list(alternative(exceptions, groupdata)))
    tests = evaluate(rows)
    keep = [
        r
        for r in tests
        if r["pair_holm"] < 0.05
        or r["comparison"] == "resveratrol"
        and r["kind"] == "other"
    ]
    needed = {key(r) for r in keep + exceptions}
    labels = [
        {"comparison": k, "kind": t, "index": i, "term": names[k, t, i]}
        for k, t, i in sorted(needed)
    ]
    save_csv(folder / "labels.csv", labels)
    flagged = [
        report({**r, "term": names[key(r)]}) for r in keep if r["pair_holm"] < 0.05
    ]
    save_csv(folder / "adjusted.csv", flagged)
    save_csv(
        folder / "denominators.csv", [{**r, "term": names[key(r)]} for r in exceptions]
    )
    save_csv(
        folder / "resveratrol.csv",
        [
            report({**r, "term": names[key(r)]})
            for r in keep
            if r["comparison"] == "resveratrol" and r["kind"] == "other"
        ],
    )
    sums = list(summary(groupdata, tests))
    save_csv(folder / "comparison.csv", sums)
    print("Coverage", Counter(r["kind"] for r in tests), len(tests), "rows")
    print("Tested", sum(int(r["tests"]) > 0 for r in sums), "pairs")
    print(
        {
            col: sum(r[col] for r in sums)
            for col in (
                "zero_both",
                "crude_below_05",
                "pair_below_05",
                "all_below_05",
                "increases",
                "decreases",
            )
        }
    )
    print("Different denominators", len(exceptions))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Local registry trials directory")
    p.add_argument("--tables", type=Path, default=DEST)
    a = p.parse_args()
    run(a.tables, a.cache)
