"""Trace each candidate trial through the outcome labels and earlier arm reviews."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from directory import outcomes
from scan import norm, read, save, scan, setup, sha


def broad(d, s):
    q = norm(s)
    if d == "copd":
        return bool(
            re.search(
                r"\b(?:borg|modified medical research council|bdi tdi|tdi|sg rq|mrc|peak flow|exercise time|cat score|breath\w*|lung volume\w*|pulmonary symptoms?|respiratory question\w*|shuttle|bronchodil\w*|airway\w*|vital capacity|copd assessment|ic trough|expiratory|aerosol resistance|lung capacit\w*|respiratory domain|breathlessness|breathing|endurance|walk(?:ed|ing)?|6 min\w*|6mw\w*|short of breath)\b",
                q,
            )
        )
    if d == "osteo":
        return bool(
            re.search(
                r"\b(?:bone|vertebra\w*|lumbar|fragility|hip fracture|osteoc\w*|skeletal|hip bmd|resorption|bone mineral|bisphosphonate|dxa|trabec\w*|telopeptide\w*|procollagen|femoral|tibial|trabecular|fractur\w*)\b",
                q,
            )
        )
    return bool(
        re.search(
            r"\b(?:mini mental|mental status|mental state|adcs|activities|barthel|daily living|processing speed|symbol|alzheimer\w*|mmse|moca|recall|cog\w*|dementia|deterioration scale|memory|stroop|trail making|learning|visual recognition|verbal|reaction time|intellectual|executive|sustained attention|recogni\w*|fluency|digit span|dsst|functional (?:ability|capacity)|updrs (?:part )?(?:2|ii)|independent living|self care|functioning score|global rating|dementia)\b",
            q,
        )
    )


def tier(d, text, description, unit, focus):
    q = norm(text)
    t = norm(text + " " + description)
    if re.search(
        r"\b(?:serious )?(?:adverse events?|toxicities|toxicity|safety profile|grade 3 or|grade 4 or)\b",
        q,
    ):
        return "event"
    if d == "osteo":
        if re.search(
            r"\b(?:osteocalcin|bone.*?(?:markers?|resorption|turnover|formation|alkaline|collagen|metabolism)|ctx|bap|ntx|p1np|pinp|procollagen|crosslaps|bsap|telopeptide\w*)\b",
            q,
        ):
            return "marker"
        if (
            re.search(
                r"\b(?:skeletal related events?|symptomatic skeletal|skeletal events?|sre|ssre|sse)\b",
                q,
            )
            and "fractur" not in q
        ):
            return "composite"
        if re.search(
            r"\b(?:fracture\w*|vertebral deformit\w*|hip break\w*|broken bone\w*|vertebral (?:height|compression))\b",
            q,
        ):
            return "fracture"
        if re.search(
            r"\b(?:femoral|spine|hip|bone strength|bone mineral|bone mass|bone density|bmd|absorptiometry|bone loss|bone quality|trabecular|bone volume|radius|forearm|tibia)\b",
            q,
        ):
            return "structure"
        if re.search(
            r"\b(?:t score\w*|t scores?)\b", norm(unit + " " + text + " " + description)
        ) and not broad(d, t):
            return "unrelated scale"
    if d == "copd":
        if "chronic obstructive" in q and not re.search(
            r"symptom|score|quality|activity|function|exacerb|breath|walk|questionnaire|assess|test",
            q,
        ):
            return "review"
        if re.search(
            r"\b(?:shortness of breath|breathing (?:difficult\w*|problem\w*)|dyspn\w*|breathless\w*|borg|difficulty breathing|difficulties breathing|short of breath|respiratory symptom\w*|breathing discomfort)\b",
            q,
        ):
            return "breathing"
        if re.search(
            r"\b(?:sgrq\w*|st george s|saint george|copd assessment|cat score|respiratory questionnaire|copd symptom\w*|respiratory quality|cough and sputum|breathlessness cough and sputum scale|chronic respiratory questionnaire)\b",
            q,
        ):
            return "symptoms"
        if re.search(
            r"\b(?:peak (?:expiratory )?flow\w*|pefr?|expiratory flow|dlco|diffus\w* capacity|lung function|forced expiratory|forced vital|flow volume|sgaw|specific airway|respiratory function|spirometr\w*|pulmonary function|fev\w*|fvc|inspiratory capacity|residual volume|lung capacity|airway resistance|hyperinflation|transfer factor|tlc)\b",
            q + " " + norm(unit),
        ):
            return "airflow"
        if re.search(
            r"\b(?:exacerbation\w*|respiratory (?:failure|distress)|pulmonary hospitalization\w*|airway distress)\b",
            q,
        ):
            return "respiratory event"
        if re.search(
            r"\b(?:6\s?m(?:w[td]|in\w*)|six minute|iswt|eswt|walk\w*|endurance|shuttle|exercise (?:tolerance|duration|time|capacity)|time to exhaustion)\b",
            q,
        ):
            return "exercise"
        if re.search(r"mucus clearance|mucociliary|sputum", q):
            return "clearance"
    if d == "alz":
        if re.search(
            r"\b(?:memory|working memory|recall|delayed recognition|word learning|verbal learning|paired associates|verbal list|r?avlt\w*|hvlt\w*|object recognition|digit span|word list|short term retention|story learning|word recognition|n back|paired learning|letter number sequencing)\b",
            q,
        ):
            return "memory"
        if re.search(
            r"\b(?:st(r)?oop|digit symbol|symbol digit|sdmt|cognit\w*|neurocogn\w*|trail making|ados? cog|adas ?cog\w*|moca|mmse|csdd score|functional assessment questionnaire|mental state|mental status|executive function|dsst|fluency|cognitive|clinical dementia rating|cdr sb|dementia (?:scale|rating)|neuropsycholog\w*|wechsler|rbans|montreal cog\w*|dementia scale|cantab|cogstate|groton maze|memory test|stroop|mini cog|digit vigilance)\b",
            q,
        ):
            return "cognition"
        if re.search(
            r"\b(?:everyday function\w*|daily function\w*|adls?|iadls?|barthel|katz|lawton|daily living|daily activit\w*|usual activit\w*|self care|independent living|activities of daily living|updrs (?:part )?(?:2|ii)|disability assessment for dementia|functional independence|daily activit\w*)\b",
            q,
        ):
            return "activity"
        if re.search(r"neuropsychiatric inventory|npi |agitation", q):
            return "behavior"
    if focus in {"definition", "only target"}:
        return "review definition" if broad(d, q) else "reference in definition"
    return "review"


def previous():
    prior = defaultdict(list)
    for path, tag in [
        ("other_trials/review", "role"),
        ("paired_trials/design", "design_review"),
        ("direct_trials/comparisons", "design"),
        ("other_trials/event_review", "role"),
    ]:
        for r in read("../" + path + ".csv"):
            prior[r["trial"], r["key"]].append(path.split("/")[1] + "/" + r[tag])
    return prior


def here(k, aliases, groups):
    terms = {x for x in aliases.split("|") if x}
    return [
        str(i + 1)
        for i, g in enumerate(groups)
        if any(" " + a + " " in " " + norm(g.get("title", "")) + " " for a in terms)
    ]


def extract(d, n, o, header, known, q, grouping, meds):
    intro = o.get("title", "")
    dd = o.get("description", "")
    unit = o.get("unitOfMeasure", "")
    title = bool(q.get("title_match"))
    entry = []
    for j, c in enumerate(o.get("classes", []), 1):
        for pos, inner in enumerate([c, *c.get("categories", [])]):
            label = inner.get("title", "")
            if label and scan(d, label):
                entry.append((j, pos, label))
    nested = bool(entry)
    col = bool(q.get("unit_match"))
    where = (
        "row"
        if nested
        else "title"
        if title
        else "unit"
        if col
        else "definition"
        if q["signals"]
        else "only target"
    )
    g = o.get("groups", [])
    pp = [
        str(i + 1)
        for i, t in enumerate(g)
        if re.search(
            r"\bplacebo\w*\b|\bcontrol\b|\bstandard (?:of )?care\b|\busual care\b|\bvehicle\b",
            t.get("title", ""),
            re.IGNORECASE,
        )
    ]
    known_role = []
    same = []
    for f in grouping:
        k = f["key"]
        if n in meds[k]["combined_ids"].split("|"):
            same.append(k)
        known_role.extend(known[n, k])
    other = not q["kind"] in {"PRIMARY", "SECONDARY"}
    extra = q["known_words"] != "True" and bool(q["signals"])
    match = (
        sorted({tier(d, label, "", "", where) for _, _, label in entry})
        if entry
        else []
    )
    lab = tier(d, intro, dd, unit, where)
    status = o.get("reportingStatus", "")
    if status == "NOT_POSTED":
        category = "not reported"
    elif not extra and q["known_words"] == "True" and not other:
        category = "previous"
    elif nested:
        category = "nested"
    elif where in ("unit", "title"):
        category = "named"
    elif lab in [
        "review definition",
        "marker",
        "activity",
        "exercise",
        "airflow",
        "cognition",
        "breathing",
        "clearance",
        "memory",
        "structure",
        "fracture",
        "symptoms",
        "respiratory event",
    ]:
        category = "synonym"
    elif where == "only target":
        category = "other in target"
    else:
        category = "in description"
    out = {
        "trial": n,
        "idx": q["idx"],
        "kind": q["kind"],
        "target": header["target"],
        "model": header["model"],
        "status": status,
        "known": q["known_words"],
        "extra": extra,
        "already": len(same),
        "matches": len(grouping),
        "where": where,
        "stage": category,
        "title": q["title"],
        "unit": q["unit"],
        "time": q["time"],
        "signals": q["signals"],
        "reading": lab,
        "rows": len(entry),
        "row_reading": "|".join(match),
        "first_row": entry[0][2] if entry else "",
        "groups": len(g),
        "references": "|".join(pp),
        "sha256": q["digest"],
    }
    return out, entry


def load(root, n):
    z = json.loads((root / (n + ".json")).read_text())
    return z


def by_trial(data):
    out = defaultdict(list)
    for r in data:
        out[r["trial"]].append(r)
    return out


def prepare(root):
    """Cache only matching labels from the archived result headers."""
    from scan import sources

    folder = root / "selected"
    folder.mkdir(exist_ok=True)
    need = {v["trial"] for v in read("drugs.csv.gz")}
    for n, study in sources(root):
        if n in need:
            (folder / (n + ".json")).write_text(json.dumps(study))
            need.remove(n)
    if need:
        raise ValueError("absent trial")
    return folder


def run(folder, verify):
    d = setup()[0]
    index = {r["trial"]: r for r in read("directory.csv.gz")}
    found = by_trial(read("drugs.csv.gz"))
    q = by_trial(read("outcomes.csv.gz"))
    meds = {r["key"]: r for r in read("../paired_trials/medicines.csv")}
    prev = previous()
    cases = []
    sub = []
    arms = []
    for n in sorted(q):
        header = index[n]
        if header["adult"] != "True":
            continue
        needs = [
            r
            for r in q[n]
            if (r["known_words"] != "True" and r["signals"])
            or header["target"] == "True"
        ]
        if not needs:
            continue
        z = load(folder, n)
        if sha(z) != header["digest"]:
            raise ValueError(n)
        os = outcomes(z)
        for item in needs:
            x = os[int(item["idx"]) - 1]
            if item["digest"] != sha(x):
                raise ValueError(n)
            report, entries = extract(d, n, x, header, prev, item, found[n], meds)
            cases.append(report)
            for j, l, s in entries:
                sub.append(
                    {
                        "trial": n,
                        "idx": item["idx"],
                        "section": j,
                        "category": l,
                        "label": s,
                        "interpretation": tier(d, s, "", "", "row"),
                    }
                )
        for u in found[n]:
            k = u["key"]
            words = "|".join([u["terms"], u["aliases"]])
            t = meds[k]
            arms.append(
                {
                    "trial": n,
                    "key": k,
                    "name": u["name"],
                    "lab": u["lab"],
                    "target": header["target"],
                    "plan": t["kept"],
                    "lists": t["lists"],
                    "earlier": t["combined"],
                    "same": n in t["combined_ids"].split("|"),
                    "review": "|".join(prev[n, k]),
                    "terms": words,
                    "intervention": u["intervention"],
                    "source": u["group"],
                    "model": header["model"],
                    "matched_arms": "|".join(
                        sorted(
                            {"|".join(here(k, words, o.get("groups", []))) for o in os}
                            - {""}
                        )
                    ),
                }
            )
    for name, recs in [("screen", cases), ("nested", sub), ("designs", arms)]:
        save(name + ".csv.gz", recs, verify)
    print(
        d,
        len(cases),
        len(arms),
        len(sub),
        Counter(x["stage"] for x in cases if x["extra"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--prepare", action="store_true", help="Rebuild selected/ from a raw cache"
    )
    args = p.parse_args()
    if args.prepare:
        args.folder = prepare(args.folder)
    run(args.folder, not args.write)
