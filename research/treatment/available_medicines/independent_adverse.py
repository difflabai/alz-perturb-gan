"""Independent symptom data and inference checks using optional SciPy and statsmodels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep

import adverse

HERE = Path(__file__).resolve().parent
DEST = HERE / "extension/tolerability"


def read(name):
    with name.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if name.suffix == ".tsv" else ","))


def require(condition, desc):
    if not condition:
        raise ValueError(desc)


def from_source(cache):
    """Go directly from indexed trial arms to counts without the extraction library."""
    inputs = read(HERE / "groups.tsv") + read(HERE / "extension/groups.tsv")
    aggregates = {i["comparison"]: i for i in read(DEST / "arms.csv")}
    terms = {}
    labels = {}
    for g in inputs:
        k = g["id"]
        a = aggregates[k]
        require(g["nct_id"] == a["nct_id"], "Trial lookup")
        require(
            (a["treated_arm"], a["control_arm"])
            == (g.get("drug", g.get("agent")), g.get("control", g.get("comparator"))),
            "Arm order",
        )
        if not g["events"]:
            require(k in {"twins", "lungvital"}, "Unmapped trial")
            continue
        raw = json.loads((cache / (a["nct_id"] + ".json")).read_text())
        module = raw["resultsSection"]["adverseEventsModule"]
        require(
            str(module["frequencyThreshold"]) == a["threshold_percent"], "Threshold"
        )
        indices = [int(v) for v in g["events"].split(":")]
        arms = [module["eventGroups"][j] for j in indices]
        require(len(arms) == 2 and arms[0]["id"] != arms[1]["id"], "Assignment")
        for category in ("serious", "other"):
            for col, arm in zip(("treated", "control"), arms, strict=True):
                require(
                    int(a[category + "_" + col]) == arm[category + "NumAffected"]
                    and int(a[category + "_n_" + col]) == arm[category + "NumAtRisk"],
                    "Safety totals",
                )
            block = module.get(category + "Events", [])
            require(int(a[category + "_terms"]) == len(block), "Term count")
            for i, item in enumerate(block):
                key = (k, category, i)
                values = {}
                for col, arm in zip(("treated", "control"), arms, strict=True):
                    (obs,) = [x for x in item["stats"] if x["groupId"] == arm["id"]]
                    values.update(
                        {
                            col: str(obs["numAffected"]),
                            "n_" + col: str(obs["numAtRisk"]),
                            "events_" + col: str(obs.get("numEvents", "")),
                        }
                    )
                terms[key] = values
                labels[key] = item["term"]
    for row in read(DEST / "labels.csv"):
        require(row["term"] == labels[identify(row)], "Event label")
    return terms


def identify(r):
    return r["comparison"], r["kind"], int(r["index"])


def independent(rows, cache):
    if cache:
        source = from_source(cache)
        require(len(source) == len(rows), "Unmatched event counts")
    by_pair = defaultdict(list)
    seen = set()
    intervals = []
    uncorrected = []
    flags = []
    for i, r in enumerate(rows):
        key = identify(r)
        require(key not in seen, "Duplicate recorded event")
        seen.add(key)
        if cache:
            require(
                all(r[k] == v for k, v in source[key].items()), "Count or denominator"
            )
        by_pair[r["comparison"]].append(i)
        a, n, b, m = [
            int(r[k]) for k in ("treated", "n_treated", "control", "n_control")
        ]
        uncorrected.append(
            fisher_exact([[a, n - a], [b, m - b]], alternative="two-sided").pvalue
        )
        lo, hi = confint_proportions_2indep(
            a, n, b, m, method="newcomb", compare="diff"
        )
        intervals.append([100 * (a / n - b / m), 100 * lo, 100 * hi])
        flags.append(
            abs(a * m - b * n) * (100 if r["kind"] == "serious" else 20) >= n * m
        )
    p = np.array(uncorrected)
    adjusted = multipletests(p, method="holm")[1]
    within = np.zeros_like(p)
    for indices in by_pair.values():
        within[indices] = multipletests(p[indices], method="holm")[1]
    # Only after independently computing the results, compare the entire vectors.
    primary = adverse.evaluate(rows)
    errors = []
    for stat, expected in zip(
        ("difference_pp", "low_pp", "high_pp", "p", "pair_holm", "all_holm", "size"),
        [*np.transpose(intervals), p, within, adjusted, flags],
        strict=True,
    ):
        got = np.array([float(r[stat]) for r in primary])
        errors.append(np.max(np.abs(expected - got)))
        if stat in ("p", "pair_holm", "all_holm"):
            np.testing.assert_array_equal(expected < 0.05, got < 0.05)
            np.testing.assert_allclose(expected, got, rtol=1e-8, atol=1e-250)
        else:
            np.testing.assert_allclose(expected, got, rtol=0, atol=1e-10)
    kept = {identify(r): r for r in read(DEST / "adjusted.csv")}
    require(
        set(kept) == {identify(rows[j]) for j in np.flatnonzero(within < 0.05)},
        "Displayed terms",
    )
    for j in np.flatnonzero(within < 0.05):
        r = kept[identify(rows[j])]
        np.testing.assert_allclose(
            [
                float(r[col])
                for col in (
                    "difference_pp",
                    "low_pp",
                    "high_pp",
                    "p",
                    "pair_holm",
                    "all_holm",
                    "size",
                )
            ],
            [*intervals[j], p[j], within[j], adjusted[j], flags[j]],
            rtol=1e-8,
            atol=1e-250,
        )
    print(
        f"{len(rows)} terms, {len(by_pair)} pairs. Source check {bool(cache)}. Maximum absolute error for intervals (pp) {max(errors[:3]):.3g}, raw and adjusted P {max(errors[3:6]):.3g}"
    )


def review():
    """Alternate aggregate calculation of the conditional regression, missingness and harms."""
    from scipy.stats import t, ttest_ind_from_stats

    data = read(DEST / "visits.tsv")
    a, b = [
        {k: float(val) for k, val in r.items() if k not in ("arm", "trial", "source")}
        for r in data
        if r["trial"] == "us"
    ]

    def compare(left, right):
        np.testing.assert_allclose(left, right, atol=2e-9, rtol=1e-10)

    for row in read(DEST / "conditional.csv"):
        # Assemble the normal equations from moments. There are no generated subjects.
        gram = np.zeros((4, 4))
        for arm, indicator in [(a, 1), (b, 0)]:
            n = arm["observed"]
            means = np.array([1, indicator, arm["start"], arm["end"]])
            if row["missing_sd"].isdigit():
                total = arm["randomized"]
                sx = (total - 1) * arm["start_sd"] ** 2 - (total - n - 1) * float(
                    row["missing_sd"]
                ) ** 2
            else:
                sx = (n - 1) * arm["start_sd"] ** 2
            sy = (n - 1) * arm["end_sd"] ** 2
            xy = (sx + sy - (n - 1) * arm["change_sd"] ** 2) / 2
            gram += n * np.outer(means, means)
            gram[2:, 2:] += np.array([[sx, xy], [xy, sy]])
        inv = np.linalg.inv(gram[:3, :3])
        beta = inv @ gram[:3, 3]
        df = gram[0, 0] - len(beta)
        scale = (gram[3, 3] - beta @ gram[:3, 3]) / df
        se = np.sqrt(scale * inv[1, 1])
        lo, hi = t.interval(0.95, df, loc=beta[1], scale=se)
        compare(
            [beta[2], beta[1], se, df, lo, hi],
            [
                float(row[c])
                for c in ("slope", "contrast", "se", "df", "lower", "upper")
            ],
        )
    for row in read(DEST / "tipping.csv"):
        restored = []
        for arm, side in [(a, "treated"), (b, "control")]:
            restored.append(
                np.average(
                    [arm["change"], float(row[side + "_missing_change"])],
                    weights=[arm["observed"], arm["randomized"] - arm["observed"]],
                )
            )
        compare(restored[0] - restored[1], float(row["margin"]))
    symptoms = read(DEST / "symptom_counts.csv")
    death = next(r for r in symptoms if r["endpoint"] == "death")
    for r in symptoms:
        x, n, y, m = [
            int(r[k]) for k in ("treated", "n_treated", "control", "n_control")
        ]
        lo, hi = confint_proportions_2indep(
            x, n, y, m, method="newcomb", compare="diff"
        )
        compare(
            100 * np.array([x / n - y / m, lo, hi]),
            [float(r[c]) for c in ("difference_pp", "low_pp", "high_pp")],
        )
    for row in read(DEST / "death.csv"):
        finals = []
        for arm, side in [(a, "treated"), (b, "control")]:
            d = int(death[side])
            missing = arm["randomized"] - arm["observed"] - d
            finals.append(
                np.average(
                    [arm["end"], float(row["missing_alive_" + side]), 0],
                    weights=[
                        arm["observed"],
                        missing,
                        d if row["measure"] == "composite" else 0,
                    ],
                )
            )
        compare(finals[0] - finals[1], float(row["final_difference"]))
        if row["measure"] == "composite":
            compare(
                (finals[0] - a["start"]) - (finals[1] - b["start"]),
                float(row["change_difference"]),
            )
        else:
            require(row["change_difference"] == "", "Unknown survivor baseline")
    for row in read(DEST / "dha.csv"):
        x, n, y, m = [
            int(row[k]) for k in ("treated", "n_treated", "control", "n_control")
        ]
        lo, hi = confint_proportions_2indep(
            x, n, y, m, method="newcomb", compare="diff"
        )
        compare(
            100 * np.array([x / n - y / m, lo, hi]),
            [float(row[c]) for c in ("difference_pp", "low_pp", "high_pp")],
        )
        compare(fisher_exact([[x, n - x], [y, m - y]]).pvalue, float(row["p"]))
    for name, field, n in [
        ("us", "change", "observed"),
        ("trans", "end", "randomized"),
    ]:
        # Conditional on all 15 per arm in the smaller study.
        test = ttest_ind_from_stats(
            *[
                float(item[k])
                for item in data
                if item["trial"] == name
                for k in (field, field + "_sd", n)
            ],
            equal_var=False,
        )
        print(f"{name} unadjusted Welch two-sided P {test.pvalue:.5f}")
    print(
        f"{len(symptoms)} report contrasts, four DHA checks, missing score, death and baseline scenarios verified"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Optional directory of registry trial JSON files"
    )
    args = parser.parse_args()
    independent(read(DEST / "terms.csv"), args.cache)
    review()
