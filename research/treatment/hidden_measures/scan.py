"""Find additional clinical outcomes from label fields without downloading effects."""

import argparse
import csv
import gzip
import io
import json
import re
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from directory import ROOT, check, outcomes

sys.path.insert(0, str(ROOT.parent / "paired_trials"))
import screen
from inventory import norm, setup
from screen import EXTRA, TARGET, sha
from search import WORDS

NEW = {
    "copd": {
        "air volume": r"fev 1|fev 1s|fevone|fev1s|pefr?|peak (?:expiratory )?flow|(?:tlc|total lung capacity)|(?:lung|airway) resistance|airflow (?:obstruction|limitation)|diffusi\w+ capacity|dlco|transfer factor|rv tlc",
        "breathing scales": r"st george s|saint george s|georges? respiratory|transition dyspn\w+|mahler|copd assessment test|clinical copd questionnaire|breathless\w*|short of breath|(?:difficulty|trouble|problems?) (?:in )?breathing|breathing problems?|mrc breath\w+|mrc dysp\w+|bronc[h]?itis symptom\w*|breath\w* discomfort|muc\w+ clearance|sputum (?:weight|volume)",
        "walking": r"6 min(?:ute)?s? (?:walk\w*|distance)|6 mw[dt]|walk\w* distance|shuttle (?:walk|test)|iswt|eswt|incremental shuttle|time to exhaustion|exercise duration",
        "exacerbations": r"moderate (?:to |or |and )?severe exacerbation\w*|(?:respiratory|pulmonary|airway) (?:distress|failure|hospitalization\w*)",
    },
    "osteo": {
        "fracture wording": r"broken bone\w*|(?:bone|hip) break\w*|vertebral (?:height|collapse|compression)|skeletal (?:related |morbidity )?events?|non ?vertebral|fragility|major osteoporotic",
        "bone mass": r"bone (?:mineralisation|mineralization|loss)|(?:hip|spine|lumbar|femoral neck|femur|radial|radius|trochanter) (?:bone )?(?:mass|t score|z score|density)|t scores?|trabecular (?:density|bone)|(?:areal|volumetric) density|densi[t]?ometr\w*|bone quality|qct|p qct|bone mineral",
        "bone marker": r"p1cp|pinc?p|u ?ntx|ntx i|dpd creatinine|bone (?:alkaline phosphatase|markers?|metabolism|degradation)|bone remodeling|c terminal telopeptide|n terminal telopeptide|telopeptides?|bsap",
    },
    "alz": {
        "memory tests": r"delayed (?:free |verbal )?(?:response|retention|reproduction)|word learning|word generation|immediate reproduction|semantic fluency|language fluency|verbal learning|hopkins (?:adult|verbal)|visual recognition|remembering|forgetful\w*|story learning|list recognition|mental status exam\w*|digit symbol|digit sequencing|spatial span|(?:letter|category|phonemic) fluency|digit vigilance|paired learning|short blessed|phonological fluency|trail mak\w*|symbol digit|sdmt|repeated battery|reaction time task|neurocognitive",
        "functional scales": r"barthel|functional assessment questionnaire|clinical dementia|katz (?:scale|index)|daily living|independent living|daily activit(?:y|ies)|self care|usual activit(?:y|ies)|health assessment questionnaire disability|lawton|disability assessment for dementia|alzheimer s disease cooperative|alzheimer s disease assessment|cdr sum|cdrs? (?:global|score|scale)|cdrsb|mini cog|montreal cog\w*",
    },
}


@cache
def patterns(d):
    return {
        k: re.compile(r"\b(?:" + p + r")\b")
        for k, p in (WORDS[d] | EXTRA[d] | NEW[d]).items()
    }


def scan(d, t):
    text = norm(t)
    return {k for k, p in patterns(d).items() if p.search(text)}


def fields(o):
    yield "title", o.get("title", "")
    yield "unit", o.get("unitOfMeasure", "")
    for cl in o.get("classes", []):
        yield "class", cl.get("title", "")
        for cat in cl.get("categories", []):
            yield "category", cat.get("title", "")
    yield "definition", o.get("description", "")


def labels(d, o):
    hits = defaultdict(set)
    for f, s in fields(o):
        if s:
            hits[f].update(scan(d, s))
    old = bool(hits["title"] & WORDS[d].keys()) and o.get("type") in (
        "PRIMARY",
        "SECONDARY",
    )
    more = bool(hits["title"] & EXTRA[d].keys()) and o.get("type") in (
        "PRIMARY",
        "SECONDARY",
    )
    signals = sorted(set().union(*hits.values()))
    return dict(
        signals="|".join(signals),
        usual_title=old,
        extra_title=more,
        **{
            f + "_match": "|".join(sorted(hits[f]))
            for f in ("title", "unit", "class", "category", "definition")
        },
    )


def read(path):
    path = ROOT / path
    op = gzip.open if path.name.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rr, verify=False):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rr[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rr)
    content = buf.getvalue().encode()
    path = ROOT / path
    if verify:
        data = path.read_bytes()
        if content != (gzip.decompress(data) if path.name.endswith(".gz") else data):
            raise ValueError(path)
    else:
        path.write_bytes(
            gzip.compress(content, mtime=0) if path.name.endswith(".gz") else content
        )


def sources(root):
    if (
        json.loads((root / "version.json").read_text())["dataTimestamp"]
        != "2026-12-16T10:00:05"
    ):
        raise ValueError("version")
    seen = set()
    for f in sorted((root / "labels").glob("batch*.json")):
        items = json.loads(f.read_text())
        for z in items["studies"]:
            n = check(z)
            if n in seen:
                raise ValueError("duplicate")
            seen.add(n)
            yield n, z
    if len(seen) != 48786:
        raise ValueError("registry")


def groupmatch(matcher, proto, rs, oo):
    found = screen.labels.trial_info(matcher, proto, rs)
    names = {g["title"] for o in oo for g in o.get("groups", []) if "title" in g}
    for k, _, terms in matcher([{"type": "OTHER", "name": n} for n in sorted(names)]):
        found.setdefault(k, ("outcome", terms))
    return found


def run(root, verify):
    d, _, _, terms, _ = setup()
    matcher = screen.matches(terms)
    roster = {r["key"]: r for r in read("../parent_levels/current.csv")}
    prior = {r["trial"]: r["updated"] for r in read("../other_trials/protocols.csv.gz")}
    cross = {r["trial"] for r in read("../paired_trials/index.csv.gz")}
    earlier = {
        (r["trial"], r["key"])
        for p in [
            "other_trials/review",
            "paired_trials/design",
            "direct_trials/comparisons",
        ]
        for r in read("../" + p + ".csv")
    }
    if roster.keys() != terms.keys():
        raise ValueError("roster")
    index = []
    questions = []
    med = []
    stats = Counter()
    for n, z in sources(root):
        p = z["protocolSection"]
        design = p["designModule"]
        model = design["designInfo"].get("interventionModel", "")
        date = p["statusModule"]["lastUpdatePostDateStruct"]["date"]
        os = outcomes(z)
        rs = z.get("resultsSection", {})
        arms = p.get("armsInterventionsModule", {})
        hits = {k: (f, term) for k, f, term in matcher(arms.get("interventions", []))}
        side = groupmatch(matcher, p, rs, os)
        keys = sorted(hits.keys() | side.keys())
        words = [
            *p.get("conditionsModule", {}).get("conditions", []),
            p["identificationModule"]["briefTitle"],
        ]
        target = any(screen.has(TARGET[d], s) for s in words)
        age = p.get("eligibilityModule", {}).get("stdAges", [])
        adult = bool({"ADULT", "OLDER_ADULT"} & set(age))
        origin = "parallel" if n in prior else "other design" if n in cross else "new"
        status = (
            "new"
            if n not in prior and n not in cross
            else "revision"
            if n in prior and prior[n] != date
            else "existing"
        )
        entry = {
            "trial": n,
            "model": model,
            "version": status,
            "prior": origin,
            "updated": date,
            "adult": adult,
            "target": target,
            "drugs": len(keys),
            "measures": len(os),
            "digest": sha(z),
        }
        index.append(entry)
        if not keys:
            continue
        stats["with_drug"] += 1
        proto = set()
        for lst in p.get("outcomesModule", {}).values():
            for a in lst:
                for f in ("measure", "description"):
                    if a.get(f):
                        proto.update(scan(d, a[f]))
        count = 0
        for i, o in enumerate(os, 1):
            signals = labels(d, o)
            if not signals["signals"] and not target:
                continue
            known = (
                signals["usual_title"] or model != "PARALLEL" and signals["extra_title"]
            )
            questions.append(
                dict(
                    trial=n,
                    idx=i,
                    kind=o.get("type", ""),
                    status=o.get("reportingStatus", ""),
                    title=screen.clean(o.get("title", "")),
                    unit=screen.clean(o.get("unitOfMeasure", "")),
                    time=screen.clean(o.get("timeFrame", "")),
                    known_words=known,
                    **signals,
                    digest=sha(o),
                )
            )
            if not known and signals["signals"]:
                count += 1
        for k in keys:
            a = roster[k]
            med.append(
                {
                    "trial": n,
                    "key": k,
                    "name": a["name"],
                    "lab": a["result"],
                    "old": (n, k) in earlier,
                    "intervention": hits.get(k, ("", ""))[0],
                    "terms": hits.get(k, ("", ""))[1],
                    "group": side.get(k, ("", ""))[0],
                    "aliases": side.get(k, ("", ""))[1],
                    "extra": count,
                    "protocol": "|".join(sorted(proto)),
                }
            )
    for f, recs in [("directory", index), ("outcomes", questions), ("drugs", med)]:
        save(f + ".csv.gz", recs, verify)
    print(
        d,
        len(index),
        stats["with_drug"],
        len(med),
        len(questions),
        sum(bool(r["extra"]) for r in med),
        Counter(e["version"] for e in index),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    run(args.root, not args.write)
