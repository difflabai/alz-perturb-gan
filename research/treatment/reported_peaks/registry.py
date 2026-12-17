"""Save public aggregate numbers and compact label checks, never count a search match as a result."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from thresholds import (
    REGISTER,
    ROOT,
    STAMP,
    export,
    group,
    index,
    inputs,
    read,
)

COUNT = "participants"


def count(x, g):
    v = [
        d.get("value")
        for q in x.get("denoms", [])
        if q["units"].lower().strip()
        in (
            "participants",
            "subjects",
            "patients",
            "participant",
            "participants analyzed",
            "participants with data",
        )
        for d in q.get("counts", [])
        if d["groupId"] == g
    ]
    if len(v) == 1 and re.fullmatch(r"[0-9]+", v[0] or ""):
        return int(v[0])
    return ""


def digest(x):
    return hashlib.sha256(
        json.dumps(
            x, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def collapse(s):
    return " ".join(str(s).split())


def harvest(path, write):
    if json.loads((path / "version.json").read_text())["dataTimestamp"] != STAMP:
        raise ValueError("Registry release changed")
    _, leads = inputs()
    hashes = index(read(ROOT / REGISTER / "extended_queries.csv"))
    rows = []
    matches = []
    for k, ls in group(leads).items():
        body = (path / (k + ".json")).read_bytes()
        if hashlib.sha256(body).hexdigest() != hashes[k]["sha256"]:
            raise ValueError(k)
        data = json.loads(body)
        for r in ls:
            n = r["trial"]
            i = int(r["outcome"])
            z = data[n]
            p = z["protocolSection"]
            o = z["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"][i - 1]
            if (
                p["identificationModule"]["nctId"] != n
                or digest(o) != r["sha256"]
                or o.get("unitOfMeasure", "") != r["unit"]
            ):
                raise ValueError((n, i))
            g = index(o.get("groups", []), "id")
            ages = p.get("eligibilityModule", {})
            loc = {"key": k, "trial": n, "outcome": i}
            matches.append(
                dict(
                    **loc,
                    title=collapse(o.get("title", "")),
                    unit=r["unit"],
                    window=collapse(o.get("timeFrame", "")),
                    dispersion=o.get("dispersionType", ""),
                    summary=o.get("paramType", ""),
                    earliest=ages.get("minimumAge", ""),
                    healthy=ages.get("healthyVolunteers", ""),
                    matrix_term="|".join(
                        sorted(
                            {
                                x.lower()
                                for x in re.findall(
                                    r"\b(plasma|serum|blood|urine|urinary|skin|tear|tears|milk|fluid|dialysate)\b",
                                    o.get("title", "") + " " + o.get("description", ""),
                                    re.IGNORECASE,
                                )
                            }
                        )
                    ),
                )
            )
            for a, c in enumerate(o.get("classes", []), 1):
                for b, d in enumerate(c.get("categories", []), 1):
                    used = set()
                    for m in d.get("measurements", []):
                        h = m["groupId"]
                        if h in used:
                            raise ValueError((n, i, h))
                        used.add(h)
                        rows.append(
                            dict(
                                **loc,
                                block=a,
                                category=b,
                                arm=h,
                                arm_label=collapse(g[h].get("title", "")),
                                period=collapse(c.get("title", "")),
                                level=collapse(d.get("title", "")),
                                reported=m.get("value", ""),
                                spread=m.get("spread", ""),
                                lower=m.get("lowerLimit", ""),
                                upper=m.get("upperLimit", ""),
                                total_n=count(o, h),
                                block_n=count(c, h),
                                comment=bool(m.get("comment")),
                            )
                        )
    export("outcomes.csv.gz", matches, write)
    export("groups.csv.gz", rows, write)
    print(len(matches), "matching outcomes", len(rows), "measurements")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    harvest(args.archive, args.write)
