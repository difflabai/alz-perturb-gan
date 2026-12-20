"""Extract arm intervals from the original trial, visit, groups and registered row."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from recovery import ARCHIVE, P, save


def rows(f):
    with f.open() as h:
        return list(csv.DictReader(h))


def extract(cache, check):
    a = {r["trial"]: r for r in rows(ARCHIVE / "reports.csv")}
    b = {r["trial"]: r for r in rows(ARCHIVE.parent / "everyday_choices.csv")}
    out = []
    for r in rows(ARCHIVE / "results.csv"):
        if (
            r["uncertainty"] != "95% Confidence Interval"
            or not r["active_id"]
            or not r["control_id"]
        ):
            continue
        n = r["trial"]
        source = cache / "outcomes" / (n + ".json")
        if hashlib.sha256(source.read_bytes()).hexdigest() != a[n]["outcomes_sha256"]:
            raise ValueError("Need the original registry record for " + n)
        u = json.loads(source.read_bytes())["resultsSection"]["outcomeMeasuresModule"][
            "outcomeMeasures"
        ][int(b[n]["result"]) - 1]
        if u["paramType"] != r["statistic"] or u["dispersionType"] != r["uncertainty"]:
            raise ValueError("Different statistic")
        cats = [c for k in u["classes"] for c in k["categories"]]
        row = cats[int(b[n]["row"]) - 1]
        for arm in ["active", "control"]:
            group = u["groups"][int(b[n][arm]) - 1]
            if group["id"] != r[arm + "_id"] or not int(b[n][arm]):
                raise ValueError("Wrong group")
            (x,) = [j for j in row["measurements"] if j["groupId"] == group["id"]]
            if float(x["value"]) != float(r[arm + "_value"]):
                raise ValueError("Changed value")
            out.append(
                {
                    "trial": n,
                    "arm": arm,
                    "group": group["id"],
                    "statistic": u["paramType"],
                    "center": x["value"],
                    "low": x["lowerLimit"],
                    "high": x["upperLimit"],
                    "source": a[n]["outcomes_sha256"],
                    "url": r["registry"],
                }
            )
    import pandas as pd

    save(P / "arm_limits.csv", pd.DataFrame(out), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    extract(**vars(p.parse_args()))
