"""Review all registry hits on free drug and tissue terms, including code names."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from tables import roster, save, sha

VIS = "CHEMBL473417"
TRIAL = "NCT00968981"
URL = "https://clinicaltrials.gov/study/"
REGISTERED = "2026-12-16T10:00:05"


def text_unit(u):
    return bool(
        re.search(
            r"g[ /.*-]*(?:ml|l)|mol|μm|nm(?!in)|mcg|g per|µm|unbound|ng[ /]|\bmcm\b|\bum\b|^pm$|pg\b",
            u,
            re.IGNORECASE,
        )
    )


def flags(name, x, unit_rule=text_unit):
    u = x.get("unitOfMeasure", "")
    if not unit_rule(u):
        return
    sub = [
        v.get("title", "")
        for a in x.get("classes", [])
        for v in [a, *a.get("categories", [])]
    ]
    h = " ".join([x.get("title", ""), *sub, x.get("description", "")])
    drug = name.removesuffix(" anhydrous") in h.lower()
    free = bool(
        re.search(
            r"unbound|non[- ]?(?:protein[- ]?)?bound|\bfree (?!survival|day|interval|time|and|disease|period|recovery|month|week|response|rate|at|for|from)|ultrafiltr|\(free\)",
            h,
            re.IGNORECASE,
        )
    )
    tissue = bool(
        re.search(
            r"cerebrospinal|spinal fluid|\bCSF\b|bronchoalv|lung tissue|lining fluid|bone tissue",
            h,
            re.IGNORECASE,
        )
    )
    peak = bool(re.search(r"maximum|c\s*max|peak|highest", h, re.IGNORECASE))
    if free or tissue or (drug and peak):
        return {
            "unit": u,
            "search_name": drug,
            "free_term": free,
            "tissue_term": tissue,
            "peak_term": peak,
        }


def diagnosis(trial, idx, tag):
    if not tag["free_term"] and not tag["tissue_term"]:
        return "peak lead only"
    if trial == TRIAL:
        return {
            7: "vismodegib steady state",
            8: "vismodegib peaks",
            9: "area not concentration",
            10: "area not concentration",
        }[idx]
    if trial == "NCT02947893":
        return (
            "conflicting drug name, check paper"
            if idx == 2
            else "area not concentration"
        )
    if trial == "NCT03888222" and idx in [3, 4]:
        return "bosutinib, two units for same result"
    if trial == "NCT01978236" and idx == 4:
        return "dabrafenib, one person"
    if trial == "NCT05189106" and idx == 1:
        return "baricitinib, no brain plan"
    if trial == "NCT00900237" and idx == 1:
        return "oxcarbazepine, earlier total, no brain plan"
    return "different substance or outcome"


def outcomes(z):
    return (
        z.get("resultsSection", {})
        .get("outcomeMeasuresModule", {})
        .get("outcomeMeasures", [])
    )


def signature(x):
    return hashlib.sha256(
        json.dumps(
            x, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def levels(z):
    proto = z["protocolSection"]
    if (
        proto["identificationModule"]["nctId"] != TRIAL
        or proto["eligibilityModule"]["minimumAge"] != "18 Years"
    ):
        raise ValueError("vismodegib trial")
    items = outcomes(z)
    out = []
    for pos in [7, 8]:
        item = items[pos - 1]
        if (
            item["unitOfMeasure"] != "mcM"
            or item["paramType"] != "MEAN"
            or item["dispersionType"] != "Standard Deviation"
        ):
            raise ValueError("vismodegib units")
        labels = ["QD", "TIW", "QW"]
        if [g["title"].split()[-1] for g in item["groups"]] != labels or not all(
            "oral" in g["description"] for g in item["groups"]
        ):
            raise ValueError("route or arms")
        classes = item["classes"]
        den = item["denoms"][0]["counts"]
        offsets = 1 if pos == 7 else 3
        if len(classes) != 2 * offsets:
            raise ValueError("groups")
        for j, epoch in enumerate(
            ["mean days 28-56"] if pos == 7 else ["single", "days 29-36", "days 50-57"]
        ):
            tot = classes[j]
            free = classes[j + offsets]
            if (
                "Unbound GDC-0449" not in free["title"]
                or "Total GDC-0449" not in tot["title"]
            ):
                raise ValueError("analyte")
            if pos == 7:
                ns = [int(d["value"]) for d in den]
            else:
                name1, name2 = [c["title"].split(":")[-1].strip() for c in [tot, free]]
                if name1 != name2 or not name1.casefold().startswith(
                    epoch.replace("days", "day").lower()
                ):
                    raise ValueError("epoch")
                ns = [int(x) for x in re.search(r"n=([\d,]+)", name1)[1].split(",")]
            for i, (a, b, label, n) in enumerate(
                zip(
                    tot["categories"][0]["measurements"],
                    free["categories"][0]["measurements"],
                    labels,
                    ns,
                    strict=True,
                )
            ):
                if (
                    a["groupId"] != b["groupId"]
                    or b["groupId"] != item["groups"][i]["id"]
                    or b["groupId"] != den[i]["groupId"]
                ):
                    raise ValueError("arm")
                out.append(
                    {
                        "key": VIS,
                        "name": "vismodegib",
                        "study": TRIAL,
                        "source": URL + TRIAL + "?tab=results",
                        "outcome": pos,
                        "group_id": b["groupId"],
                        "schedule": label,
                        "stage": epoch,
                        "people": n,
                        "measure": "peak" if pos == 8 else "steady state",
                        "free_uM": b["value"],
                        "sd_free": b["spread"],
                        "total_uM": a["value"],
                        "sd_total": a["spread"],
                    }
                )
    return out


def spinal(nct, z):
    which = {
        "NCT02947893": [(2, "nilotinib", "CSF", 1)],
        "NCT03888222": [
            (3, "bosutinib", "CSF Cmax", 1),
            (4, "bosutinib", "CSF Cmax", 1),
        ],
        "NCT01978236": [(4, "dabrafenib", "Dabrafenib", 0)],
    }
    records = []
    for index, name, label, j in which.get(nct, []):
        item = outcomes(z)[index - 1]
        found = [r for r in item["classes"] if r.get("title") == label]
        if len(found) != 1 or name not in item["title"].lower():
            raise ValueError("substance")
        m = found[0]["categories"][0]["measurements"][j]
        denom = item["denoms"][0]["counts"][j]
        if m["groupId"] != denom["groupId"]:
            raise ValueError("spinal arm")
        records.append(
            {
                "name": name,
                "study": nct,
                "source": URL + nct + "?tab=results",
                "outcome": index,
                "group_id": m["groupId"],
                "people": denom["value"],
                "measurement": item["paramType"],
                "value": m["value"],
                "unit": item["unitOfMeasure"],
                "sd": m.get("spread", ""),
                "period": item["timeFrame"],
                "conflict": name == "nilotinib"
                and "bosutinib" in item["description"].lower(),
            }
        )
    return records


def run(base, check):
    stamp = json.loads((base / "version.json").read_text())
    if stamp["dataTimestamp"] != REGISTERED:
        raise ValueError(
            "Registry has changed. Use the stored snapshot or re-audit new results."
        )
    queries = []
    entries = []
    identified = {}
    seen = {}
    nmeas = 0
    v = []
    brain = []
    for k, name in roster().items():
        file = base / (k + ".json")
        data = json.loads(file.read_text())
        queries.append(
            {"key": k, "name": name, "trials": len(data), "sha256": sha(file)}
        )
        for n, z in sorted(data.items()):
            key = signature(z)
            if identified.setdefault(n, key) != key:
                raise ValueError("inconsistent trial")
            if z["protocolSection"]["identificationModule"]["nctId"] != n or not z.get(
                "hasResults"
            ):
                raise ValueError("unverified study")
            seen[k, n] = len(outcomes(z))
            if n == TRIAL and k == VIS:
                v = levels(z)
            if name in ["nilotinib", "bosutinib", "dabrafenib"]:
                brain.extend(row for row in spinal(n, z) if row["name"] == name)
            for idx, x in enumerate(outcomes(z), 1):
                nmeas += 1
                tags = flags(name, x)
                if tags:
                    entries.append(
                        dict(
                            key=k,
                            name=name,
                            trial=n,
                            outcome=idx,
                            url=URL + n + "?tab=results",
                            **tags,
                            category=diagnosis(n, idx, tags),
                            digest=signature(x),
                        )
                    )
    if len(v) != 12 or len(brain) != 4:
        raise ValueError("measurement count")
    links = [
        {"key": k, "trial": n, "outcomes": count, "digest": identified[n]}
        for (k, n), count in seen.items()
    ]
    screened = [r for r in entries if r["free_term"] or r["tissue_term"]]
    info = dict(
        **stamp,
        queries=len(queries),
        records=len(links),
        trials=len(identified),
        query_measures=nmeas,
        flagged=len(entries),
        reviewed=len(screened),
        reviewed_trials=len({r["trial"] for r in screened}),
        yield_by_query_outcome=dict(Counter(r["category"] for r in entries)),
    )
    for fname, t in [
        ("registry.json", info),
        ("queries.csv", queries),
        ("links.csv.gz", links),
        ("terms.csv", entries),
        ("measured.csv", v),
        ("spinal.csv", brain),
    ]:
        save(fname, t, check)
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    run(args.directory, not args.write)
