"""Lock same-drug amounts in parallel arms. Registry label pages only."""

import argparse
import re
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "trial_events"))
from match_arms import dictionary, hits, norm, pages, rows, screen, setup, target, write

AMOUNT = re.compile(
    r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*[- ]?\s*(mg|micrograms?|milligrams?|ucg|mcg|ug|[μµ]g|g)\b",
    re.IGNORECASE,
)
FREQ = re.compile(
    r"\b(?:q\.?d\.?|b\.?i\.?d\.?|t\.?i\.?d\.?|once daily|twice daily|daily|per day|every day|once a day|three times daily)\b",
    re.IGNORECASE,
)
COMPLEX = re.compile(
    r"\b(?:then|plus|both|add on|switch(?:ed)?|followed|combination|crossover|open label|extension|cross over|with|vs|and|versus|ext|or|weight based|flexible|variable|titrated|weekly|per kg|monthly|pooled|ole)\b"
)
COMPLEX_TEXT = re.compile(
    r"\b(?:switched to|switched from|cross over|crossover|crossed over|open label extension|cross over|changed to placebo|pooled across|dose range|flexible dose|could increase|followed by placebo)\b"
)


def mg(s):
    if any(
        ch in s for ch in ("±", "+", "%", "&", "–", "—", ";", "<", ">", "~")
    ) or COMPLEX.search(norm(s)):
        return
    if re.search(
        r"(?:\bto\b|\d\s*-\s*\d|/\s*(?:kg|m[l²2]|m\^2|h(?:ou)?rs?)\b|\d,\d|\bkg\b)",
        s,
        re.IGNORECASE,
    ):
        return
    q = AMOUNT.findall(s)
    if len(q) != 1:
        return
    n, unit = q[0]
    q = Decimal(n) * (
        {"mg": 1, "milligram": 1, "milligrams": 1, "g": 1000}.get(
            unit.lower(), Decimal(".001")
        )
    )
    return q if q > 0 else None


def frequency(s):
    def f(x):
        q = x.lower().replace(".", "")
        return {"bid": 2, "twice daily": 2, "tid": 3, "three times daily": 3}.get(q, 1)

    return {f(x) for x in FREQ.findall(s)}


def save(name, records, check=False):
    write(HERE / name, records, check)


def process(d, p, a, matcher):
    ai = p.get("armsInterventionsModule", {})
    arms = ai.get("armGroups", [])
    items = ai.get("interventions", [])
    g = a.get("eventGroups", [])
    if len(g) < 3:
        return
    keys = {k for k, _, _ in matcher(items)}
    if not keys:
        return
    trial = p["identificationModule"]["nctId"]
    info = {"trial": trial, "keys": "|".join(sorted(keys))}

    def no(why):
        return info, why, []

    ages = set(p.get("eligibilityModule", {}).get("stdAges", []))
    if not ages or ages - {"ADULT", "OLDER_ADULT"}:
        return no("age")
    if len(arms) != len(g):
        return no("arm count")
    plac = [t for t in arms if t.get("type") == "PLACEBO_COMPARATOR"]
    controls = [t for t in g if "placebo" in norm(t["title"]).split()]
    if len(plac) != 1 or len(controls) != 1:
        return no("control count")
    ctrl = controls[0]
    if COMPLEX.search(norm(ctrl["title"])) or "+" in ctrl["title"]:
        return no("control label")
    if len({t["label"] for t in arms}) != len(g) or len({t["id"] for t in g}) != len(g):
        return no("repeated ID")
    gc = [t for t in g if t != ctrl]
    gc_mg = [mg(t["title"]) for t in gc]
    if None in gc_mg or len(set(gc_mg)) != len(gc):
        return no("event amounts")
    gc_hits = [hits(matcher, t["title"]) for t in gc]
    if any(len(h) != 1 for h in gc_hits) or len(set().union(*gc_hits)) != 1:
        return no("event drugs")
    key = next(iter(gc_hits[0]))
    if key not in keys:
        return no("different medicine")
    iarms = {t["label"] for t in arms}
    if any(
        not i.get("armGroupLabels") or not set(i["armGroupLabels"]) <= iarms
        for i in items
    ):
        return no("missing assignment")
    bg = [i for i in items if set(i["armGroupLabels"]) == iarms]
    if any(
        key in hits(matcher, i["name"]) or "placebo" in norm(i["name"]).split()
        for i in bg
    ):
        return no("assigned to all arms")
    ass = {
        t["label"]: [
            i for i in items if i not in bg and t["label"] in i["armGroupLabels"]
        ]
        for t in arms
    }
    if any(len(v) != 1 for v in ass.values()):
        return no("multiple interventions")
    control_i = ass[plac[0]["label"]][0]
    if (
        "placebo" not in norm(control_i["name"]).split()
        or control_i["type"] not in ("OTHER", "DRUG")
        or len(control_i["armGroupLabels"]) != 1
    ):
        return no("control intervention")
    if "+" in control_i["name"] or COMPLEX.search(norm(control_i["name"])):
        return no("control mixture")
    schedule = set()
    links = {}
    for arm in arms:
        part = arm["label"]
        field = ass[part][0]
        if norm(field["name"]) not in {
            norm(x.partition(":")[2]) for x in arm.get("interventionNames", [])
        }:
            return no("reverse mapping")
        if arm in plac:
            continue
        if arm.get("type") not in ("EXPERIMENTAL", "ACTIVE_COMPARATOR"):
            return no("active assignment")
        title = field["name"]
        if (
            "+" in title
            or "/" in title
            and re.search(r"/\s*(?!day\b)(?!d\b)[A-Za-z]", title, re.IGNORECASE)
            or COMPLEX.search(norm(title))
            or "placebo" in norm(title).split()
        ):
            return no("mixture")
        if field["type"] != "DRUG" or set(hits(matcher, title)) != {key}:
            return no("active intervention")
        qty = mg(part) or mg(title)
        if not qty or qty not in gc_mg or qty in links:
            return no("protocol amounts")
        if mg(part) and mg(title) and mg(part) != mg(title):
            return no("protocol conflict")
        if "+" in part or COMPLEX.search(norm(part)):
            return no("complex arm")
        group = gc[gc_mg.index(qty)]
        links[qty] = (arm, field, group)
        for text in [group["title"], title, part]:
            schedule.update(frequency(text))
    if len(schedule) > 1:
        return no("mixed schedules")
    text = " ".join(
        [x.get("description", "") for x in [a, *g, *items]]
        + [p["identificationModule"]["briefTitle"]]
    )
    if COMPLEX_TEXT.search(norm(text)):
        return no("periods or flexible doses")
    dm = p["designModule"]
    conditions = " | ".join(p.get("conditionsModule", {}).get("conditions", []))
    base = {
        "trial": trial,
        "key": key,
        "title": p["identificationModule"]["briefTitle"],
        "conditions": conditions,
        "target": target(d, conditions),
        "time": a.get("timeFrame", ""),
        "threshold": a.get("frequencyThreshold", ""),
        "enrollment": dm.get("enrollmentInfo", {}).get("count", ""),
        "enrollment_type": dm.get("enrollmentInfo", {}).get("type", ""),
        "updated": p["statusModule"]["lastUpdatePostDateStruct"]["date"],
        "shared": " | ".join(t["name"] for t in bg),
        "url": f"https://clinicaltrials.gov/study/{trial}?tab=results",
    }
    terms = dictionary(d)
    base.update(
        {
            src: " | ".join(
                e["term"] for e in a.get(src, []) if norm(e.get("term", "")) in terms
            )
            for src in ["seriousEvents", "otherEvents"]
        }
    )
    selected = [(0, plac[0], control_i, ctrl)] + [
        (amt, *rec) for amt, rec in sorted(links.items())
    ]
    return (
        info,
        "accepted",
        [
            dict(
                **base,
                group=e["id"],
                label=e["title"],
                arm=m["label"],
                intervention=i["name"],
                mg=format(k, "f") if k else "",
                position=j,
            )
            for j, (k, m, i, e) in enumerate(selected)
        ],
    )


def select(directory, check):
    d, panel, _, terms, _ = setup()
    match = screen.matches(terms)
    audit = []
    cohort = []
    review = (
        {r["trial"]: r for r in rows(HERE / "review.csv")}
        if (HERE / "review.csv").is_file()
        else {}
    )
    used = set()
    for p, a in pages(directory, check):
        res = process(d, p, a, match)
        if not res:
            continue
        info, reason, records = res
        if records:
            k = records[0]["key"]
            n = info["trial"]
            if n in review:
                assert k == review[n]["key"] and review[n]["reason"]
                reason = review[n]["reason"]
                used.add(n)
            else:
                cohort.extend(dict(name=panel[k]["name"], **v) for v in records)
        audit.append(dict(**info, decision=reason))
    assert used == set(review)
    hist = {r["trial"] for r in rows(ROOT / "trial_events/cohort.csv")}
    assert not hist.intersection(r["trial"] for r in cohort)
    save(
        "arms.csv",
        sorted(cohort, key=lambda r: (r["name"], r["trial"], r["position"])),
        check,
    )
    save("audit.csv", sorted(audit, key=lambda r: r["trial"]), check)
    print(
        d,
        len(audit),
        len(cohort),
        len({r["trial"] for r in cohort}),
        len({r["key"] for r in cohort}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    select(a.dir, a.check)
