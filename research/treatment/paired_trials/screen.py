"""Recover additional trial designs and outcomes without reading treatment results."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "other_trials"))
import labels
import search
from inventory import norm, rows, setup

SNAPSHOT = "2026-12-16T10:00:05"
HASH = "7b060deea719103dddaef4a1cc1c348d65666d8decfb9e395c487dd411e51825"
TARGET = {
    "copd": r"copd|emphysema\w*|chronic obstructive (?:lung|airway\w*|pulmonary)|chronic bronchitis",
    "osteo": r"osteopor\w*|osteopen\w*|low bone mass|fragility fracture\w*|bone loss|vertebral fractures?",
    "alz": r"alzheimer\w*|mild cognitive impairment|mci|subjective cognitive decline|dementia\w*|age related memory (?:loss|impairment)",
}
EXTRA = {
    "copd": {
        "airway volume": r"inspiratory capacity|residual volume|hyperinflation|specific airway (?:conductance|resistance)|sgaw|fev 0 \d|flow volume (?:loop|curve)",
        "exercise": r"six minute walk\w*|6 minute walk\w*|6mwd|6mwt|cycle endurance|exercise (?:capacity|endurance|tolerance)|endurance time|endurance shuttle walk|shuttle walk|borg (?:dysp\w*|breathlessness|scale|score)|6 min walk\w*",
    },
    "osteo": {
        "turnover": r"osteocalcin|bone (?:formation|turnover|resorption|remodel\w*|specific alkaline phosphatase)|ctx ?1|ctx i|beta ctx|p1np|pinp|n telopeptide|c telopeptide|type 1 collagen|procollagen type (?:i|1) n|telopeptide\w* of type (?:i|1) collagen|crosslaps|dexa|trap5b|trap 5b"
    },
    "alz": {
        "named instrument": r"n back|rey auditory|rey verbal|delayed match\w*|digit span|immediate recogni\w*|cantab|wechsler (?:memory|scale)|hopkins verbal|word recognition|object recognition|word pair\w*|working memor\w*|story retell\w*|pattern recognition memory|neuropsychiatric inventory|alzheimer disease assessment|short term retention|clinical dementia rating|delayed (?:matching|retention)|list learning|cogstate|groton maze|buschke|free and cued selective reminding|paired associate\w*"
    },
}


def clean(x):
    return " ".join(str(x).split())


def has(pattern, text):
    return bool(re.search(r"\b(?:" + pattern + r")\b", norm(text)))


def extra(d, t):
    return [name for name, v in EXTRA[d].items() if has(v, t)]


def sha(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def emit(stem, records, check, fields=None):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=fields or list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    raw = s.getvalue().encode("utf-8")
    path = BASE / stem
    if check:
        saved = path.read_bytes()
        if stem.endswith(".gz"):
            saved = gzip.decompress(saved)
        if raw != saved:
            raise ValueError(stem)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if stem.endswith(".gz") else raw)


def load(stem):
    path = BASE / stem
    with (gzip.open if stem.endswith(".gz") else open)(
        path, "rt", encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def registry(folder):
    if json.loads((folder / "version.json").read_text())["dataTimestamp"] != SNAPSHOT:
        raise ValueError("new date")
    data = dict(search.read_protocols(folder))
    if (
        len(data) != 7958
        or hashlib.sha256(("\n".join(sorted(data)) + "\n").encode()).hexdigest() != HASH
    ):
        raise ValueError("new sample")
    result = {}
    for n, update, rs in labels.read_labels(folder):
        ps = data[n]
        if ps["statusModule"]["lastUpdatePostDateStruct"]["date"] != update:
            raise ValueError(n)
        di = ps["designModule"]["designInfo"]
        if (
            di["allocation"] != "RANDOMIZED"
            or di.get("interventionModel") == "PARALLEL"
        ):
            raise ValueError("wrong design")
        result[n] = (ps, rs)
    if set(data) != set(result):
        raise ValueError("labels")
    return result


def menu(d, rs, target):
    for i, x in enumerate(
        rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", []), 1
    ):
        if x.get("type") not in {"PRIMARY", "SECONDARY"}:
            continue
        title = clean(x["title"])
        regular = search.classify(d, title)
        more = extra(d, title)
        if regular or more or (target and x["type"] == "PRIMARY"):
            yield {
                "position": i,
                "stage": x["type"],
                "outcome": title,
                "earlier": "|".join(regular),
                "extra": "|".join(more),
                "target_primary": int(target and x["type"] == "PRIMARY"),
            }


def matches(terms):
    for row in search.expansion(False):
        terms[row["key"]].add(row["term"])
    # Exclude every identified alias collision, also if it was a product ingredient.
    for row in rows(ROOT / "available_peaks/collisions.csv"):
        terms[row["key"]].discard(row["term"])
    return search.scan_terms(terms)


def collect(folder, check):
    d, _, _, terms, _ = setup()
    matcher = matches(terms)
    drugs = {r["key"]: r for r in rows(ROOT / "parent_levels/current.csv")}
    plans = {r["key"]: r for r in rows(ROOT / "active_parent/plans.csv")}
    previous = {r["trial"] for r in labels.readzip("protocols")}
    keys = json.loads(
        (ROOT.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    if drugs.keys() != terms.keys() or len(keys) != 33:
        raise ValueError("panel")
    reg = registry(folder)
    summaries, agenda, questions, panels = [], [], [], []
    for n, (ps, rs) in sorted(reg.items()):
        di = ps["designModule"]
        model = di["designInfo"].get("interventionModel", "")
        arms = ps.get("armsInterventionsModule", {})
        drugs_in = arms.get("interventions", [])
        hits = {k: (field, w) for k, field, w in matcher(drugs_in)}
        side = labels.trial_info(matcher, ps, rs)
        found = sorted(set(side) | set(hits))
        title = clean(ps["identificationModule"]["briefTitle"])
        cond = [clean(x) for x in ps.get("conditionsModule", {}).get("conditions", [])]
        target = any(has(TARGET[d], c) for c in [*cond, title])
        age = ps.get("eligibilityModule", {}).get("stdAges", [])
        adult = bool({"ADULT", "OLDER_ADULT"} & set(age))
        selected = list(menu(d, rs, target))
        keep = bool(found and selected and adult and n not in previous)
        s = {
            "trial": n,
            "model": model,
            "age": "|".join(age),
            "adult": int(adult),
            "target": int(target),
            "interventions": len(hits),
            "labels": len(side),
            "union": len(found),
            "old": int(any(x["earlier"] for x in selected)),
            "titles": len(selected),
            "duplicate": int(n in previous),
            "selected": int(keep),
            "protocol_sha256": sha(ps),
            "titles_sha256": sha(rs),
        }
        summaries.append(s)
        if not keep:
            continue
        for q in selected:
            questions.append(dict(trial=n, **q))
        groups = rs.get("participantFlowModule", {}).get("groups", [])
        review = {
            "trial": n,
            "title": title,
            "condition": "|".join(cond),
            "description": clean(
                di["designInfo"].get("interventionModelDescription", "")
            ),
            "treatments": "|".join(clean(x["name"]) for x in drugs_in),
            "group_labels": "|".join(clean(x["title"]) for x in groups),
        }
        panels.append(review)
        for k in found:
            methods = [m for m, v in keys.items() if k in v]
            a, b = hits.get(k, ("", ""))
            f, t = side.get(k, ("", ""))
            agenda.append(
                {
                    "trial": n,
                    "key": k,
                    "name": drugs[k]["name"],
                    "lab": drugs[k]["result"],
                    "plan": int(k in plans),
                    "kept": plans[k]["kept"] if k in plans else "",
                    "ranked": len(methods),
                    "lists": "|".join(methods),
                    "model": model,
                    "condition": int(target),
                    "age": s["age"],
                    "enrollment": di.get("enrollmentInfo", {}).get("count", ""),
                    "mask": di["designInfo"].get("maskingInfo", {}).get("masking", ""),
                    "intervention": a,
                    "term": b,
                    "source": f,
                    "group_term": t,
                    "earlier": s["old"],
                    "posted": len(selected),
                    "updated": ps["statusModule"]["lastUpdatePostDateStruct"]["date"],
                }
            )
    print(
        d,
        len(summaries),
        len(agenda),
        len(panels),
        len(questions),
        len({x["key"] for x in agenda}),
        Counter(s["model"] for s in summaries),
        Counter(s["model"] for s in agenda),
    )
    emit("index.csv.gz", summaries, check)
    emit("frozen.csv", agenda, check)
    emit("outcomes.csv", questions, check)
    emit("arms.csv", panels, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    collect(args.directory, not args.write)
