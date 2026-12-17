"""Audit registry denominators and identify free or tissue observations once per outcome."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from archive import REGISTERED, URL, diagnosis, flags, outcomes, signature, text_unit
from tables import rows, save, sha

PEAKS = {
    "00692341": ["axitinib", [13]],
    "01576406": ["crizotinib", [13]],
    "01830816": ["ixazomib", [1]],
    "01912222": ["ixazomib", [2]],
    "02170220": ["vortioxetine", [11]],
    "02334800": ["palbociclib", [8]],
    "01894256": ["olaparib", [10]],
    "02621047": ["alectinib", [2]],
    "02997163": ["talazoparib", [4, 10]],
    "02997176": ["talazoparib", [4, 10]],
    "03546608": ["tepotinib", [12]],
    "04473664": ["quizartinib", [12]],
}
UNIT = re.compile(
    r"(?i)(?:(?:nano|micro|pico|milli)?grams?|[pnµμum]?g)(?:[ .*/]*(?:\([a-z]+\)\s*)?)(?:per\s*|/\s*)?(?:[dmµu]?l\b|millilit|lit(?:er|re))|(?<![a-z])(?:pm|nm|um|mcm|µm|μm|mm)\b|mole?s?\b|mg/dl"
)
OTHERS = {r["trial_suffix"]: r["other_reason"] for r in rows("exclusions.csv")}
SOURCE = {"00968981", "02947893", "03888222", "01978236", "05189106", "00900237"}
ADDITIONAL = {"00396084", "02063230", "00940017", "01014442", "01292226", "05082909"}
OBS = set(PEAKS) | ADDITIONAL | {"00968981"}


def choices(n, i, tag):
    if n in PEAKS and i in PEAKS[n][1]:
        return PEAKS[n][0] + ", reported free peak"
    if n == "00396084" and i == 17:
        return "isoniazid and linezolid, adjusted peaks"
    if n == "02063230":
        return "selumetinib, free peak per mg"
    if n == "00940017":
        return "voriconazole, total in lung fluid"
    if n == "03834740" and i == 5:
        return "everolimus, brain tumor below reporting limit"
    if n == "01178827" and i == 2:
        return "oxybutynin, no brain plan"
    if n == "05082909":
        return (
            "penicillin V" if i <= 2 else "probenecid"
        ) + ", free level at specified time"
    if n == "01014442":
        if 5 <= i <= 8:
            return "mycophenolic acid after prodrug, peak"
        if 21 <= i <= 24:
            return "mycophenolic acid after prodrug, minimum"
    if n in SOURCE:
        if n == "03888222" and i in [6, 7]:
            return "bosutinib, area"
        x = diagnosis("NCT" + n, i, tag)
        if x == "different substance or outcome":
            return "CSF biomarker"
        return x
    if n not in OTHERS:
        raise ValueError(("review needed", n, i))
    return OTHERS[n]


def wider(u):
    return bool(text_unit(u) or UNIT.search(u))


def collect(base, check):
    stamp = json.loads((base / "version.json").read_text())
    if stamp["dataTimestamp"] != REGISTERED:
        raise ValueError("different release")
    first = {r["key"]: r["sha256"] for r in rows("queries.csv")}
    initial = {
        (r["key"], r["trial"], int(r["outcome"])): r["digest"]
        for r in rows("terms.csv")
    }
    found = {}
    files = []
    links = []
    labels = []
    subjects = {}
    reviewed = {}
    identified = {}
    checked = 0
    for r in rows("all_drugs.csv"):
        k = r["key"]
        path = base / (k + ".json")
        digest = sha(path)
        if k in first and first[k] != digest:
            raise ValueError("earlier query changed")
        data = json.loads(path.read_text())
        files.append(dict(**r, first=k in first, trials=len(data), sha256=digest))
        for trial, z in sorted(data.items()):
            h = signature(z)
            if (
                not z.get("hasResults")
                or z["protocolSection"]["identificationModule"]["nctId"] != trial
                or identified.setdefault(trial, h) != h
            ):
                raise ValueError("inconsistent study")
            n = trial.removeprefix("NCT")
            if n in OBS:
                subjects[n] = z
            links.append(
                {"key": k, "trial": trial, "outcomes": len(outcomes(z)), "sha256": h}
            )
            for i, x in enumerate(outcomes(z), 1):
                checked += 1
                tag = flags(r["name"], x, wider)
                if not tag:
                    continue
                hit = tag["free_term"] or tag["tissue_term"]
                oldunit = text_unit(tag["unit"])
                h = signature(x)
                if oldunit and k in first:
                    found[k, trial, i] = h
                cat = choices(n, i, tag) if hit else "peak lead only"
                if hit and reviewed.setdefault((trial, i), cat) != cat:
                    raise ValueError(trial)
                labels.append(
                    dict(
                        **r,
                        trial=trial,
                        outcome=i,
                        first=k in first,
                        original_units=oldunit,
                        **tag,
                        reviewed=hit,
                        category=cat,
                        sha256=h,
                        url=URL + trial + "?tab=results",
                    )
                )
    if (
        initial != found
        or subjects.keys() != OBS
        or len(files) != 593
        or len({r["key"] for r in files}) != 593
    ):
        raise ValueError("coverage mismatch")
    sel = [r for r in labels if r["reviewed"]]
    counts = dict(
        **stamp,
        queries=len(files),
        records=len(links),
        studies=len(identified),
        query_outcomes=checked,
        flagged=len(labels),
        reviewed=len(sel),
        reviewed_unique=len(reviewed),
        reviewed_studies=len({n for n, i in reviewed}),
        original_units=sum(r["original_units"] for r in sel),
        unique_categories=dict(Counter(reviewed.values())),
    )
    for f, recs in [
        ("extended_queries.csv", files),
        ("extended_links.csv.gz", links),
        ("extended_terms.csv.gz", labels),
        ("extended_registry.json", counts),
    ]:
        save(f, recs, check)
    print({k: v for k, v in counts.items() if k != "unique_categories"})
    return subjects


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    collect(args.base, not args.write)
