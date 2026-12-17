"""Extract aggregate clinical measurements and compare like with like."""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from sources import save, source

TESTS = (
    "MMSE",
    "ADAS-cog",
    "ADCS-ADL",
    "CDR-SOB",
    "NPI",
    "Caregiver Distress",
    "ADAS-Cog (Maze/No. errors)",
    "ADAS-Cog (Maze/time)",
)
GROUPS = ("placebo", "nilotinib")


def extract(doc):
    with zipfile.ZipFile(doc) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))

    def words(node):
        return " ".join(
            "".join(x.text or "" for x in node.iter() if x.tag.endswith("}t")).split()
        )

    tables = [
        [[words(c) for c in r.findall("./{*}tc")] for r in t.findall("./{*}tr")]
        for t in root.findall(".//{*}tbl")
    ]
    return tables[6:9]


def read_trial(path):
    root = ElementTree.parse(path)
    tables = root.findall(".//table-wrap")

    def table(t):
        return [
            ["".join(c.itertext()).strip() for c in r]
            for r in tables[t].findall(".//tr")
        ]

    names, enrolled, finished = table(0)[:3]
    assert [x.lower() for x in names[-2:]] == list(GROUPS)
    assert "enrolled" in enrolled[0] and "end of treatment" in finished[0]
    serious = table(1)[-1]
    assert "SAEs" in serious[0] and serious[1].startswith("5/3 ") and serious[2] == "0"
    body = " ".join("".join(root.find(".//body").itertext()).split())
    assert (
        "agitation and aggression" in body
        and "(35.5%) compared to placebo (5%)" in body
    )
    return [
        {
            "arm": arm,
            "enrolled": int(start),
            "completed": int(end.split()[0]),
            "serious_events": events,
            "people_with_serious_events": people,
        }
        for arm, start, end, events, people in zip(
            GROUPS, enrolled[1:], finished[1:], (5, 0), (3, 0), strict=True
        )
    ]


def published(row, index):
    estimate, low, high, raw, q = [
        float(n) for n in re.findall(r"-?\d*\.?\d+", " ".join(row[index : index + 2]))
    ]
    assert (
        row[1] == "nilotinib-placebo" and low <= estimate <= high and 0 <= raw <= q <= 1
    )
    return {"estimate": estimate, "low": low, "high": high, "p": raw, "fdr": q}


def clinical(cache):
    arms = read_trial(source(cache, "trial.xml"))
    averages, changes, scores = extract(source(cache, "appendix"))
    contrast = []
    reported = []
    for j, test in enumerate(TESTS):
        first, second = averages[2 + 2 * j : 4 + 2 * j]
        direct = changes[4 + 3 * j]
        level = scores[2 + j]
        assert test == first[0] == changes[2 + 3 * j][0] == level[0]
        assert [first[1], second[1]] == list(GROUPS)
        for kind, row, periods in [
            ("S9_change", direct, ("0-6", "6-12", "0-12")),
            ("S10_level", level, ("0", "6", "12")),
        ]:
            for index, period in enumerate(periods):
                reported.append(
                    dict(
                        outcome=test,
                        table=kind,
                        months=period,
                        **published(row, 2 + 2 * index),
                    )
                )
        for month, column in [(6, 4), (12, 6)]:
            row = {"outcome": test, "month": month}
            for arm, data in zip(GROUPS, (first, second), strict=True):
                n = int(data[3])
                assert n == int(data[column + 1])
                start, sd0 = map(float, data[2].split()[:3:2])
                end, sd1 = map(float, data[column].split()[:3:2])
                for key, value in zip(
                    ("n", "start", "start_sd", "end", "end_sd", "change"),
                    (n, start, sd0, end, sd1, round(end - start, 1)),
                    strict=True,
                ):
                    row[f"{arm}_{key}"] = value
            row["nil_minus_placebo_change"] = round(
                row["nilotinib_change"] - row["placebo_change"], 1
            )
            contrast.append(row)
    daily = next(d for d in contrast if d["month"] == 12 and d["outcome"] == "ADCS-ADL")
    # Equal membership at baseline and follow-up is an assumption. Four
    # one-decimal means can move the difference by up to 4 x 0.05 points.
    missing = []
    for arm in arms:
        name = arm["arm"]
        absent = arm["enrolled"] - daily[f"{name}_n"]
        sign = 1 if name == "placebo" else -1
        for rounding in (-0.2, 0, 0.2):
            gap = round(daily["nil_minus_placebo_change"] + rounding, 2)
            delta = sign * gap * arm["enrolled"] / absent
            missing.append(
                {
                    "arm_varied": name,
                    "missing": absent,
                    "observed_gap_scenario": gap,
                    "missing_minus_observed_for_tie": round(delta, 4),
                }
            )
    save("participants.csv", arms)
    save("scores.csv", contrast)
    save("reported.csv", reported)
    save("missing.csv", missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    clinical(parser.parse_args().cache)
