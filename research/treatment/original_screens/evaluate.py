"""Score matched assay results without using outcomes as identity evidence."""

import functools
import gzip
import json
import operator
from collections import defaultdict

from match import BASE, TESTS, e, libraries, lock, path, registries

YES, NO, OPEN = "pass", "fail", "unknown"
FOLLOW = {
    "airway": [743267, 743402],
    "quantity": [1224864],
    "bone": [624132, 624133, 624134, 720490, 720724, 743415, 588342],
    "tau": [],
    "translation": [1276],
}
DUPLICATE = {743417: 624132}
REQUIRED = {"airway": (2, 8), "bone": (4, 75)}
LEVEL = {"airway": 7.58, "bone": 12.46, "translation": 2}


def combine(calls):
    x = set(calls)
    return next(iter(x)) if len(x) == 1 else OPEN


def require(calls):
    if NO in calls:
        return NO
    return YES if calls and all(c == YES for c in calls) else OPEN


def active(r):
    return {
        "Active": YES,
        "Inactive": NO,
        "Inconclusive": OPEN,
        "Unspecified": OPEN,
        "": OPEN,
    }[r["PUBCHEM_ACTIVITY_OUTCOME"]]


def inhibitor(r):
    if active(r) != YES:
        return active(r)
    if r["Phenotype"] == "Inhibitor":
        return YES
    return NO if r["Phenotype"] == "Activator" else OPEN


def clean(r):
    return {YES: NO, NO: YES, OPEN: OPEN}[active(r)]


def assays(links):
    lookup = e.index(links, ("aid", "sid"))
    all_data = json.loads(gzip.decompress((BASE / "readings.json.gz").read_bytes()))
    files = e.index(e.rows(BASE / "files.csv"), ("aid",))
    if set(files) != set(all_data):
        raise ValueError("assays differ")
    groups = defaultdict(list)
    for aid, item in all_data.items():
        if int(aid) in DUPLICATE and item != all_data[str(DUPLICATE[int(aid)])]:
            raise ValueError("changed duplicate")
        for row in item["records"]:
            r = dict(zip(item["columns"], row, strict=True))
            sid = r["PUBCHEM_SID"]
            v = lookup.pop((aid, sid))
            if v["row"] != r["PUBCHEM_RESULT_TAG"] or v["cid"] != r["PUBCHEM_CID"]:
                raise ValueError("material")
            if v["status"] in ("exact", "salt"):
                groups[(int(aid), v["cid"])].append(r)
    if lookup:
        raise ValueError("missing readings")
    return groups


def replications(r):
    return [v for k, v in r.items() if k.startswith("REPLICATE_")]


def replicated(panel, r):
    count, cut = REQUIRED[panel]
    scores = replications(r)
    if len(scores) != count:
        raise ValueError("fields")
    component = [YES if v and e.number(v) >= cut else NO if v else OPEN for v in scores]
    return require([active(r)] + component)


def translation(r):
    if active(r) == NO:
        return NO
    h = r["PS_Inh_2uM"]
    return require([active(r), YES if h and e.number(h) > 45 else NO if h else OPEN])


def signal(panel, records):
    first = records[0]
    if panel == "tau":
        a, b, c = records
        return require([inhibitor(a), inhibitor(b), clean(c)])
    if panel == "translation":
        return require([translation(first), combine([clean(r) for r in records[1:]])])
    if panel in REQUIRED:
        return replicated(panel, first)
    if panel == "quantity":
        return active(first)
    raise ValueError(panel)


def result(panel, row, later):
    together = [row] + later
    strict = signal(panel, together)
    loose = active(row) if panel in REQUIRED else strict
    return strict, loose


def read_panel(panel, pairs, groups):
    ids = TESTS[panel]
    strict = []
    loose = []
    calls = []
    sub = []
    counts = []
    triggered = False
    linked = []
    for cid, sid in pairs:
        eligible = [
            [r for r in groups[i, cid] if not sid or r["PUBCHEM_SID"] == sid]
            for i in ids
        ]
        if not all(eligible):
            raise ValueError("missing link")
        primary, *rest = eligible
        if sid and any(len(x) != 1 for x in eligible):
            raise ValueError("tau sid")
        extra = functools.reduce(operator.iadd, rest, [])
        for r in primary:
            a, b = result(panel, r, extra)
            strict.append(a)
            loose.append(b)
            calls.append(r["PUBCHEM_ACTIVITY_OUTCOME"])
            triggered |= active(r) == YES
            if panel in REQUIRED:
                counts.append(str(sum(bool(v) for v in replications(r))))
            sub.append(r["PUBCHEM_SID"])
            linked.append(
                int(
                    all(
                        any(v["PUBCHEM_SID"] == r["PUBCHEM_SID"] for v in others)
                        for others in rest
                    )
                )
            )
    return {
        "sids": "|".join(sub),
        "submissions": len(sub),
        "all_same_sid": int(all(linked)) if len(ids) > 1 else "",
        "primary_calls": "|".join(calls),
        "any_active": int(triggered),
        "readings_per_row": "|".join(counts),
        "row_result": "|".join(strict),
        "outcome": combine(strict),
        "conflict": int({YES, NO} <= set(strict)),
        "lab_calls": combine(loose),
        "label_conflict": int({"Active", "Inactive"} <= set(calls)),
    }


def follow(panel, cids, groups):
    texts = []
    repeated = {}
    for cid in sorted(cids):
        calls = {}
        for i in FOLLOW[panel]:
            data = groups.get((i, cid), [])
            if data:
                calls[i] = combine([active(v) for v in data])
                texts.append(
                    f"{cid} {i} "
                    + "/".join(r["PUBCHEM_ACTIVITY_OUTCOME"] for r in data)
                )
        if panel == "airway":
            repeated[cid] = require([calls.get(i, OPEN) for i in (743267, 743402)])
        if panel == "bone":
            repeated[cid] = require(
                [calls.get(624132, OPEN)]
                + [
                    {YES: NO, NO: YES, OPEN: OPEN}[calls.get(i, OPEN)]
                    for i in (624133, 624134)
                ]
            )
    return {
        "follow_ups": "|".join(texts),
        "follow_only": combine(repeated.values()) if repeated else "",
        "passing_follow_cids": "|".join(k for k, v in repeated.items() if v == YES),
    }


def peaks(rows):
    free = [
        r
        for r in rows
        if r["kind"] in ("estimated free", "measured free")
        and r["free_min_uM"]
        and r["free_max_uM"]
    ]
    return {
        "group_records": len(rows),
        "free_records": len(free),
        "updated_min_uM": min((e.number(r["free_min_uM"]) for r in free), default=""),
        "updated_max_uM": max((e.number(r["free_max_uM"]) for r in free), default=""),
    }


def exposures(k, panel, enrolled, current, outside, clinical):
    q = current.get(k, {})
    if k in current:
        low = q["free_peak_min_uM"]
        high = q["free_peak_max_uM"]
        source = q["reference"]
    else:
        z = outside[k]
        vals = [e.number(z[f]) for f in ("main_peak", "alternative_peak") if z[f]]
        low = min(vals, default="")
        high = max(vals, default="")
        source = "wider" if vals else "none"
    group = peaks(clinical.get(k, []))
    level = LEVEL.get(panel, "")

    def upper(peak):
        return "" if not peak or not level else int(level > e.number(peak))

    return dict(
        level_uM=level,
        gene_assessment=q.get("result", ""),
        prior_type=source,
        earlier_min_uM=low,
        earlier_max_uM=high,
        above_earlier=upper(high),
        **group,
        above_updated=upper(group["updated_max_uM"]),
    )


def main(check):
    enrolled, current = registries()
    outside = e.index(
        e.rows("wider_plates/drugs.csv.gz", ["key", "main_peak", "alternative_peak"])
    )
    clinical = defaultdict(list)
    for r in e.rows("active_parent/levels.csv"):
        clinical[r["key"]].append(r)
    links = e.rows(BASE / "materials.csv")
    lock(links, enrolled, current, True)
    all_groups = assays(links)
    overlap = e.index(e.rows(BASE / "overlap.csv"), ("panel", "pool", "key"))
    output = []
    for panel, population, drugs in libraries(links):
        results = []
        for k, ids in sorted(drugs.items()):
            r = overlap.pop((panel, population, k))
            matched = read_panel(panel, ids, all_groups)
            followup = follow(panel, {p[0] for p in ids}, all_groups)
            levels = exposures(k, panel, enrolled, current, outside, clinical)
            output.append(
                {
                    **{k: v for k, v in r.items() if k not in ("selected", "original")},
                    **matched,
                    **followup,
                    **levels,
                }
            )
            if r["ranked"] == "1":
                results.append(
                    {"id": k, "name": r["name"], "outcome": matched["outcome"]}
                )
        if population == "exact" and path(panel).exists():
            e.save(path(panel) / "outcomes.csv", results, check)
    if overlap:
        raise ValueError("not all matches accounted for")
    e.save(BASE / "results.csv", output, check)
    return output


if __name__ == "__main__":
    main(e.checkarg())
