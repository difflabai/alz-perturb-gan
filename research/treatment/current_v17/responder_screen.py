"""Find trials reporting improvement alongside an average score."""

import argparse
import json
import re
from pathlib import Path

from outside_search import HERE, QUERY, N, rows, save, search, stamp, write

OUT = HERE / "responders"
SCREEN = OUT / "screen.csv"
ID = OUT / "screen.json"
ANCHOR = HERE / "outside" / "search.json"
SCALE = r"CIBIC|CGI(?:C|[- ]?I)?\b|\bCIC\b|\bADCS.?(?:CGI|CGIC)|clinical global|global (?:assessment|rating|function|change|impression)|impression of change|impression of improvement"
COUNT = r"."


def screened(entries):
    out = []
    for s in entries:
        p = s["protocolSection"]
        z = p["identificationModule"]
        key = z["nctId"]
        q = p["designModule"]
        if (
            q["studyType"] != "INTERVENTIONAL"
            or q.get("designInfo", {}).get("allocation") != "RANDOMIZED"
        ):
            continue
        ds = p.get("armsInterventionsModule", {}).get("interventions", [])
        if not {y["type"] for y in ds} & {"DRUG", "BIOLOGICAL", "DIETARY_SUPPLEMENT"}:
            continue
        ms = (
            s.get("resultsSection", {})
            .get("outcomeMeasuresModule", {})
            .get("outcomeMeasures", [])
        )
        series = [
            (
                str(i),
                m["title"]
                + " "
                + " ".join(c.get("title", "") for c in m.get("classes", [])),
            )
            for i, m in enumerate(ms, 1)
        ]
        pick = [
            k
            for k, t in series
            if re.search(SCALE, t, re.IGNORECASE) and re.search(COUNT, t, re.IGNORECASE)
        ]
        if not pick:
            continue
        out.append(
            {
                "trial": key,
                "headings": "|".join(pick),
                "study": z["briefTitle"].replace("\n", " ").strip(),
                "url": "https://clinicaltrials.gov/study/" + key + "?tab=results",
            }
        )
    return out


def identity():
    return {
        p.relative_to(HERE).as_posix(): stamp(p)
        for p in (
            ANCHOR,
            HERE / "RESPONDERS_PLAN.md",
            HERE / "outside_search.py",
            Path(__file__),
            SCREEN,
        )
    }


def meta():
    a = json.loads(ANCHOR.read_bytes())
    if a["params"] != QUERY or a["total"] != N:
        raise ValueError("Check original search")
    return {k: a[k] for k in ("version", "params", "total", "headings_sha256")}


def verify():
    a = json.loads(ID.read_bytes())
    s = rows(SCREEN)
    if a != dict(**meta(), files=identity(), selected=len(s)) or sorted(
        {r["trial"] for r in s}
    ) != [r["trial"] for r in s]:
        raise ValueError("Search changed")
    return s, a


def run(folder, check, refresh):
    if folder is None:
        if refresh or not check:
            raise ValueError("Supply directory")
        verify()
        return
    if refresh:
        search(folder)
    v = meta()
    if stamp(folder / "headings.json") != v["headings_sha256"] or json.loads(
        (folder / "query.json").read_bytes()
    ) != {"version": v["version"], "params": QUERY}:
        raise ValueError("Require pinned snapshot")
    r = screened(json.loads((folder / "headings.json").read_bytes()))
    save(SCREEN, r, check)
    write(
        ID,
        (
            json.dumps(
                dict(**v, files=identity(), selected=len(r)), sort_keys=True, indent=2
            )
            + "\n"
        ).encode(),
        check,
    )
    verify()
    print(len(r), "selected from", N)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("--refresh", action="store_true")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
