"""Recover separate development, available target and reserved target registry tables."""

import argparse
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RAW = "https://clinicaltrials.gov/api/v2/studies/"


def study(number, cache=None):
    if cache:
        return json.loads((cache / (number + ".json")).read_text())
    with urlopen(RAW + number, timeout=30) as response:
        return json.load(response)


def save(name, data, write):
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path = ROOT / name
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError("Published or derived values changed: " + name)


def endpoints(st):
    return st["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]


def development(cache):
    ms = endpoints(study("NCT00235716", cache))
    rows = []
    for pos, key, sign in (
        (0, "ADL", 1),
        (2, "MMSE", 1),
        (3, "ADAS", -1),
        (4, "NPI", -1),
        (5, "caregiver_hours", -1),
    ):
        m = ms[pos]
        assert (
            m["paramType"] == "LEAST_SQUARES_MEAN"
            and m["dispersionType"] == "Standard Error"
        )
        assert [v["title"] for v in m["groups"]] == [
            "Vitamin E",
            "Memantine",
            "Vitamin E + Memantine",
            "Placebo",
        ]
        for c in m["classes"]:
            match = re.fullmatch(r"(\d+) months minus baseline", c["title"])
            if not match:
                assert c["title"] == "Average change from baseline"
                continue
            vals = {i["groupId"]: i for i in c["categories"][0]["measurements"]}
            rows.append(
                {
                    "measure": key,
                    "month": int(match[1]),
                    "sign": sign,
                    "means": [float(vals[f"OG00{i}"]["value"]) for i in (3, 0, 1, 2)],
                    "placebo_se": float(vals["OG003"]["spread"]),
                }
            )
    assert len(rows) == 40
    return rows


def factorial(cache, reserved):
    ms = endpoints(study("NCT05081219", cache))
    out = {}
    targets = (
        (("both", 2),) if reserved else (("placebo", 3), ("insulin", 0), ("empa", 1))
    )
    for i, key, sign in [(1, "PACC5", 1), (2, "ADAS14", -1)]:
        m = ms[i]
        assert (
            key.split("1")[0][:4] in m["title"]
            or key == "ADAS14"
            and "ADAS-Cog 14" in m["title"]
        )
        assert m["paramType"] == "MEAN" and m["dispersionType"] == "Standard Deviation"
        assert [g["title"] for g in m["groups"]] == [
            "Intranasal Insulin and Empagliflozin Placebo",
            "Empagliflozin and Intranasal Insulin Placebo",
            "Intranasal Insulin and Empagliflozin",
            "Placebo",
        ]
        vals = {
            v["groupId"]: v for v in m["classes"][0]["categories"][0]["measurements"]
        }
        n = {v["groupId"]: int(v["value"]) for v in m["denoms"][0]["counts"]}
        out[key] = {"sign": sign, "arms": {}}
        for name, j in targets:
            g = f"OG00{j}"
            out[key]["arms"][name] = {
                "mean": float(vals[g]["value"]),
                "sd": float(vals[g]["spread"]),
                "n": n[g],
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["development", "available", "reserved"])
    p.add_argument("--cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    rows = (
        development(a.cache)
        if a.part == "development"
        else factorial(a.cache, a.part == "reserved")
    )
    save(a.part + ".json", rows, a.write)
    print("Verified", a.part, "registry aggregates")
