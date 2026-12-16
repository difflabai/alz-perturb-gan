"""Match review decisions to the original groups. Counts describe coverage, never effects."""

import argparse
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

from counts import denominators, validate_units
from extract_results import BASE, emit, get_study, read, rows
from freeze import freeze

PAIR = ("trial", "key")
SINGLE = "one ingredient"
LATER = "follow-up by assignment"
EVENT_ROLES = {"single ingredient", "shared placebo", "separate cohorts"}
SCOPE = {
    "copd": {
        "NCT00372112": "COPD in current and former smokers",
        "NCT03625986": "tobacco use without a COPD requirement",
    },
    "osteo": {
        "NCT00382070": "fracture risk after breast cancer treatment",
        "NCT01453049": "fracture reports in diabetes",
        "NCT02536508": "bone safety in COPD",
    },
    "alz": {
        "NCT00071721": "Alzheimer disease",
        "NCT00736996": "mild cognitive impairment",
        "NCT00543855": "Lewy body dementia",
        "NCT00814658": "mixed dementia",
        "NCT01278407": "Lewy body dementia",
        "NCT02660983": "dementia associated with cerebrovascular disease",
        "NCT00935493": "aging",
        "NCT02874924": "aging",
        "NCT00091949": "after stroke or transient ischemic attack",
        "NCT00038727": "diabetes prevention follow-up",
        "NCT04221750": "older adults with obesity and frailty",
        "NCT03733132": "older adults with insulin resistance",
    },
}
# A section can carry the visit even if the time frame spans several phases.
CONTROLLED = {
    ("NCT00159861", "9"): {"Week 4", "Week 8", "Week 12", "Week 16"},
    ("NCT01559129", "5"): {"Week 12", "Week 24", "Week 36"},
    ("NCT00994682", "19"): {
        f"{site} BMD at month 18" for site in ("Spine", "Femoral Neck", "Hip", "Wrist")
    },
}


def index(data, fields):
    out = {}
    for r in data:
        k = tuple(r[f] for f in fields)
        if k in out:
            raise ValueError(f"Repeated {k}")
        out[k] = r
    return out


def checked(frozen, field, reviews):
    required = index([r for r in frozen if r[field] == "1"], PAIR)
    got = index(reviews, PAIR)
    if got.keys() != required.keys():
        raise ValueError(f"Incomplete {field} review")
    for k, r in sorted(got.items()):
        src = required[k]
        if not r["role"] or src["name"] != r["name"]:
            raise ValueError(f"Ingredient mismatch {k}")
        if field == "titles":
            if src["earlier_link"] != "0":
                raise ValueError(f"Prior record reused {k}")
            if (r["role"] in {SINGLE, LATER}) != bool(r["pairs"]) or (
                r["pairs"] and not r["questions"]
            ):
                raise ValueError(f"Unmatched decision {k}")
        elif (r["role"] in EVENT_ROLES) != bool(r["treated"]) or bool(
            r["treated"]
        ) != bool(r["comparator"]):
            raise ValueError(f"Unmatched event decision {k}")
    return got


def finite(value):
    try:
        return Decimal(value).is_finite()
    except InvalidOperation:
        return False


def phase(q, a):
    label = a["section_label"]
    if q["trial"] == "NCT02974114" and "pre-treatment" in label.lower():
        return "baseline"
    limit = CONTROLLED.get((q["trial"], q["outcome"]))
    if limit and label.split(" (n=")[0] not in limit:
        return "later period"
    for t in [q["time"], label, a["category_label"]]:
        if t.lower() in ("baseline", "screening", "week 0") or (
            re.search(r"\bbaseline\b", t, re.IGNORECASE)
            and t == label
            and not re.search(
                r"change|since|from|minus|through|post |pre-dose", t, re.IGNORECASE
            )
        ):
            return "baseline"
    return ""


def assess(q, a, b):
    if ref := phase(q, a):
        return ref
    if (q["trial"], q["outcome"]) == ("NCT00386100", "17"):
        return "conflicting group labels"
    if (q["trial"], q["outcome"]) == ("NCT04930744", "6"):
        return "conflicting uncertainty"
    for g in [a, b]:
        if not finite(g["value"]):
            return "value unavailable"
        num = g["section_n"] or g["outcome_n"]
        if not re.fullmatch(r"[1-9]\d* Participants", num):
            return "denominator unclear"
    return "paired"


def describe(r, rec):
    return {
        "trial": r["trial"],
        "key": r["key"],
        "name": r["name"],
        "role": r["role"],
        "conditions": rec["conditions"],
        "min_age": rec["min_age"],
        "max_age": rec["max_age"],
        "enrollment": rec["enrollment"],
        "study_status": rec["status"],
        "source": rec["source"],
    }


def arm(row, fields, side):
    return {f"{side}_{k}": row[k] for k in fields}


def outcomes(study, reviews, records, metadata, measures, analyses):
    questions = index(metadata, ["trial", "outcome"])
    lookup = index(measures, ["trial", "outcome", "section", "category", "group"])
    sections = defaultdict(set)
    for n, j, s, c, g in lookup:
        sections[(n, j)].add((s, c))
    tests = defaultdict(list)
    for a in analyses:
        groups = a["groups"].split("|")
        if len(set(groups)) == 2 and len(groups) == 2:
            tests[(a["trial"], a["outcome"], frozenset(groups))].append(a["analysis"])
    context = [
        "group",
        "arm",
        "outcome_n",
        "section_n",
        "value",
        "spread",
        "lower",
        "upper",
        "note",
    ]
    for (n, k), review in sorted(reviews.items()):
        if not review["pairs"]:
            continue
        extra = records[n,]
        seen = set()
        has_pair = False
        for spec in review["pairs"].split("|"):
            if not re.fullmatch(r"[1-9]\d*-OG\d+-OG\d+", spec):
                raise ValueError(spec)
            j, g, h = spec.split("-")
            ref = (n, j, frozenset([g, h]))
            if g == h or ref in seen:
                raise ValueError(f"Invalid contrast {n}, {spec}")
            seen.add(ref)
            q = questions[n, j]
            if not q["signals"] or q["status"] != "POSTED" or not sections[n, j]:
                raise ValueError(f"Unselected question {n}, {j}")
            for s, c in sorted(sections[n, j], key=lambda p: tuple(map(int, p))):
                a = lookup[n, j, s, c, g]
                b = lookup[n, j, s, c, h]
                fields = [
                    "time",
                    "type",
                    "units",
                    "statistic",
                    "spread_type",
                    "section_label",
                    "category_label",
                ]
                if (
                    any(a[t] != b[t] for t in fields)
                    or a["time"] != q["time"]
                    or a["type"] != q["kind"]
                ):
                    raise ValueError(f"Inconsistent outcomes {n}, {j}")
                status = assess(q, a, b)
                count = denominators(n, a, b)
                if status == "paired":
                    if count["n_source"] == "exceeds outcome total":
                        status = "conflicting denominator"
                    else:
                        validate_units(a, count["with_detail_n"])
                        validate_units(b, count["control_detail_n"])
                has_pair |= status == "paired"
                yield {
                    **describe(review, extra),
                    "scope": SCOPE[study].get(n, "other population"),
                    "question": review["questions"],
                    "outcome": j,
                    "section": s,
                    "category": c,
                    "title": q["title"],
                    "population": q["population"],
                    **{t: a[t] for t in fields},
                    "status": status,
                    **count,
                    **arm(a, context, "with"),
                    **arm(b, context, "control"),
                    "analyses_for_groups": "|".join(tests[ref]),
                    "review": review["note"],
                }
        if not has_pair:
            raise ValueError(f"No usable pair {n}, {k}")


def people(row, affected="affected", denominator="at_risk"):
    try:
        return (
            0 <= int(row[affected]) <= int(row[denominator])
            and int(row[denominator]) > 0
        )
    except (TypeError, ValueError):
        return False


def events(reviews, records, groups, serious):
    info = index(groups, ["trial", "group"])
    lookup = index(serious, ["trial", "position", "group"])
    positions = defaultdict(set)
    for n, i, g in lookup:
        positions[n].add(i)
    for (n, k), review in sorted(reviews.items()):
        if not review["treated"]:
            continue
        rec = records[n,]
        if int(rec["matching_terms"]) != len(positions[n]):
            raise ValueError(f"Missing serious event term {n}")
        seen = set()
        for g, h in zip(
            review["treated"].split("|"), review["comparator"].split("|"), strict=True
        ):
            if g == h or frozenset((g, h)) in seen:
                raise ValueError(f"Invalid event groups {n}")
            seen.add(frozenset((g, h)))
            a, b = info[n, g], info[n, h]
            common = ["group", "arm", "serious", "serious_n", "deaths", "death_n"]
            value = {
                **describe(review, rec),
                "period": rec["event_period"],
                "limits": rec["event_limits"],
                **arm(a, common, "with"),
                **arm(b, common, "control"),
                "review": review["note"],
            }
            for pos in sorted(positions[n], key=int) or [""]:
                left = lookup[n, pos, g] if pos else {}
                right = lookup[n, pos, h] if pos else {}
                fields = ["term", "system", "assessment", "source", "note"]
                if pos and (
                    not left["term"]
                    or any(left[t] != right[t] for t in fields)
                    or a["arm"] != left["arm"]
                    or b["arm"] != right["arm"]
                ):
                    raise ValueError(f"Mismatched serious event {n} {pos}")
                ok = people(left) and people(right) if pos else False
                counts = ["affected", "at_risk"]
                yield {
                    **value,
                    "position": pos,
                    "term": left.get("term", ""),
                    "system": left.get("system", ""),
                    "assessment": left.get("assessment", ""),
                    "vocabulary": left.get("source", ""),
                    "term_note": left.get("note", ""),
                    **{
                        f"{prefix}_{t}": side.get(t, "")
                        for prefix, side in [("with", left), ("control", right)]
                        for t in counts
                    },
                    "status": ("paired" if ok else "denominator or count unclear")
                    if pos
                    else "no matching term",
                }


def verify_inventory(frozen, known):
    cohort, controls = freeze()
    for before, after in ((cohort, frozen), (controls, known)):
        compare = {
            k: {s: str(v) for s, v in r.items()} for k, r in index(before, PAIR).items()
        }
        if compare != index(after, PAIR):
            raise ValueError("Frozen cohort changed")


def coverage(frozen, known, pairs, adverse):
    current = index(rows(BASE / "exposure_gaps/current.csv"), ["key"])
    panels = index(rows(BASE / "growth_panels/coverage.csv"), ["key"])
    plans = {
        k
        for (k,), r in panels.items()
        if r["new_high_uM"] or (r["current_plan"] and not r["warnings_near_plan"])
    }
    if set(current) != set(panels):
        raise ValueError("Unmatched lab ledger")
    sources = defaultdict(lambda: defaultdict(set))

    def include(row, field):
        key = row["key"]
        if current[key,]["name"] != row["name"]:
            raise ValueError(key)
        sources[key][field].add(row["trial"])

    for r in known:
        if r["comparison"] == "1":
            include(r, "prior")
    for r in frozen:
        if (
            bool(int(r["planned_lab"])) != (r["key"] in plans)
            or current[r["key"],]["result"] != r["lab"]
        ):
            raise ValueError(r["key"])
        if r["titles"] == "1":
            include(r, "titles")
        if r["events"] == "1":
            include(r, "eligible_events")
    for r in pairs:
        if r["status"] == "paired":
            include(r, "additional" if r["role"] == SINGLE else "followup")
            if r["type"] == "PRIMARY" and r["role"] == SINGLE:
                include(r, "primary")
    for r in adverse:
        include(r, "event_groups")
        if r["status"] == "paired":
            include(r, "reported_terms")

    measures = [
        "prior",
        "titles",
        "additional",
        "primary",
        "followup",
        "eligible_events",
        "event_groups",
        "reported_terms",
    ]
    result = {}
    for (key,), v in sorted(current.items(), key=lambda x: (x[1]["name"], x[0])):
        links = sources[key]
        if links["prior"] & (links["additional"] | links["followup"]):
            raise ValueError(f"Double counting {key}")
        result[key] = {
            "key": key,
            "name": v["name"],
            "lab": v["result"],
            "planned_lab": int(key in plans),
            **{tag: len(links[tag]) for tag in measures},
            **{tag + "_ids": "|".join(sorted(links[tag])) for tag in measures},
        }
    picks = json.loads(
        (BASE.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )

    def summarize(group, keys):
        if len(set(keys)) != len(keys):
            raise ValueError(group)
        lst = [result[k] for k in keys]
        return {
            "group": group,
            "medicines": len(lst),
            **{m: sum(bool(r[m]) for r in lst) for m in measures},
            "first": sum(not r["prior"] and bool(r["additional"]) for r in lst),
            "combined": sum(bool(r["prior"] or r["additional"]) for r in lst),
            "additional_names": "|".join(
                sorted(r["name"] for r in lst if r["additional"])
            ),
        }

    for name, lst in picks.items():
        if len(lst) != 10:
            raise ValueError(name)
    groups = [
        summarize("All", list(result)),
        summarize(
            "Too little data",
            [k for k, r in result.items() if r["lab"] == "Too little data"],
        ),
        summarize("Planned lab", sorted(plans)),
    ]
    groups.extend(summarize(k, v) for k, v in picks.items())
    return list(result.values()), groups


def run(check):
    study = get_study()
    frozen = read("frozen.csv")
    known = read("known.csv")
    verify_inventory(frozen, known)
    records = index(read("records.csv.gz"), ["trial"])
    if set(records) != {(r["trial"],) for r in frozen}:
        raise ValueError("Missing source record")
    titles = checked(frozen, "titles", read("review.csv"))
    selected = checked(frozen, "events", read("event_review.csv"))
    pairs = list(
        outcomes(
            study,
            titles,
            records,
            read("questions.csv.gz"),
            read("values.csv.gz"),
            read("contrasts.csv.gz"),
        )
    )
    adverse = list(events(selected, records, read("safety.csv"), read("serious.csv")))
    drugs, groups = coverage(frozen, known, pairs, adverse)
    for filename, data in [
        ("pairs.csv.gz", pairs),
        ("event_pairs.csv", adverse),
        ("medicines.csv", drugs),
        ("coverage.csv", groups),
    ]:
        emit(filename, data, check)
    print(
        study,
        Counter(r["status"] for r in pairs),
        Counter(r["status"] for r in adverse),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
