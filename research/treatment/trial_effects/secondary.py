"""Secondary and co-primary context selected after viewing the results. No relabeling."""

import argparse

import pandas as pd

from adjudicate import HERE, PROJECTS, arms, get, local, save, specs, therapy


def details(n, ordinal, ix, ai, description, groups):
    m = local(n, "results")["outcomeMeasuresModule"]["outcomeMeasures"][ordinal - 1]
    sec = m["classes"][ix]
    if len(sec["categories"]) != 1:
        raise ValueError(n + " category")
    c = sec["categories"][0]
    denoms = c.get("denoms", sec.get("denoms", m.get("denoms", [])))
    if len(denoms) != 1:
        raise ValueError(n + " denominators")
    keys = arms("OG", groups)
    vals = [get(c["measurements"], "groupId", k).get("value", "") for k in keys]
    nums = [get(denoms[0]["counts"], "groupId", k)["value"] for k in keys]
    if n == "NCT00430300":
        if "14, 16, 29, 15" not in sec["title"]:
            raise ValueError(sec["title"])
        nums = [29, 15]
    if n == "NCT00874497":
        if "13, 9" not in sec["title"]:
            raise ValueError("Symptom visit")
        nums = [13, 9]
    if n == "NCT01448850":
        if "134, 123" not in sec["title"]:
            raise ValueError("Questionnaire visit")
        nums = [123, 134]
    a = m["analyses"][int(ai)] if ai != "-" else {}
    if a and set(a["groupIds"]) != set(keys):
        raise ValueError(n + " group IDs")
    return {
        "trial": n,
        "outcome_index": ordinal,
        "class_index": ix,
        "analysis": ai,
        "measure": description,
        "groups": "|".join(keys),
        "active": vals[0],
        "placebo": vals[1],
        "active_n": nums[0],
        "placebo_n": nums[1],
        "unit": m.get("unitOfMeasure", ""),
        "statistic": a.get("paramType", ""),
        "estimate_as_posted": a.get("paramValue", ""),
        "interval_percent": a.get("ciPctValue", ""),
        "sides": a.get("ciNumSides", ""),
        "lower": a.get("ciLowerLimit", ""),
        "upper": a.get("ciUpperLimit", ""),
        "p_field": a.get("pValue", ""),
        "record": "https://clinicaltrials.gov/study/" + n + "?tab=results",
    }


def run(write):
    schedule = specs()
    rows = []
    for line in (HERE / "secondary.txt").read_text().splitlines():
        t, o, c, a, description = line.split(" ", 4)
        n = "NCT" + t
        rows.append(details(n, int(o), int(c), a, description, schedule[n][0]))
    df = pd.DataFrame(rows)
    if df.duplicated(["trial", "outcome_index"]).any():
        raise ValueError("Duplicate")
    count = 0
    for study in PROJECTS:
        base = therapy(study)
        x = pd.read_csv(base / "adjudicated.csv")
        table = x[["trial", "name"]].merge(df, on="trial", how="inner", validate="1:m")
        count += len(table)
        save(base / "secondary.csv", table, write)
        print(
            study,
            table.trial.nunique(),
            len(table),
            x[~x.trial.isin(table.trial)].name.tolist(),
        )
    if count != len(df):
        raise ValueError("Unmatched outcome")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    run(ap.parse_args().write)
