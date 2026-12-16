"""Cross-check the submissions behind each apparent signal and the remaining gaps."""

import re
from collections import defaultdict

from evaluate import FOLLOW, OPEN, YES, active, assays, replications
from match import BASE, STUDY, TESTS, e, registries


def consolidate(data, check):
    old = defaultdict(set)
    for r in e.rows("cell_checks/comparison.csv"):
        if r["outcome"] in ("pass", "fail"):
            old[r["key"]].add(r["panel"])
    t = e.index(e.rows("paired_trials/medicines.csv"))
    _, current = registries()
    exact = defaultdict(dict)
    wider = defaultdict(dict)
    for r in data:
        if r["key"] not in current:
            continue
        (exact if r["pool"] == "exact" else wider)[r["key"]][r["panel"]] = r
    records = []
    for k, q in sorted(current.items(), key=lambda p: p[1]["name"].casefold()):
        a = exact[k]
        b = wider[k]
        if t[k]["lab"] != q["result"] or set(a) - set(b):
            raise ValueError(k)
        open_lab = q["result"] == "Too little data"
        known = any(r["outcome"] != OPEN for r in a.values())
        alt = any(r["outcome"] != OPEN for r in b.values())
        result = {
            "key": k,
            "name": q["name"],
            "gene_decision": q["result"],
            "missing": int(open_lab),
            "previous_cells": "|".join(sorted(old[k])),
            "old_known": int(bool(old[k])),
            "paired_trials": int(t[k]["combined"]),
            "exact_match": int(bool(a)),
            "matched_answer": int(known),
            "new_answer": int(open_lab and known and not old[k]),
            "signal": int(any(r["any_active"] == "1" for r in a.values())),
            "with_salts": int(bool(b)),
            "salt_answer": int(alt),
            "extra_answer": int(open_lab and alt and not known),
            "lost_answer": int(open_lab and known and not alt),
        }
        for panel in TESTS:
            for tag, rows in (("", a), ("_including_salts", b)):
                result[panel + tag] = (
                    rows[panel]["outcome"] if panel in rows else "no matched set"
                )
        records.append(result)
    e.save(BASE / "medicines.csv", records, check)

    def total(v):
        return sum(r[v] for r in records if r["missing"])

    grp = [r for r in records if r["missing"]]

    def summary(field):
        return {
            "old": total("old_known"),
            "answered": total(field),
            "combined": sum(1 for r in grp if r["old_known"] or r[field]),
            "any_source": sum(
                1 for r in grp if r["old_known"] or r[field] or r["paired_trials"]
            ),
            "tests_and_trials": sum(1 for r in grp if r[field] and r["paired_trials"]),
        }

    out = {
        "study": STUDY,
        "listed": len(records),
        "gaps": len(grp),
        "matched": total("exact_match"),
        "with_salts": total("with_salts"),
        "lost": total("lost_answer"),
        "extra": total("extra_answer"),
        "first": total("new_answer"),
        "exact": summary("matched_answer"),
        "alternative": summary("salt_answer"),
    }
    e.public(BASE / "coverage.json", out, check)
    return out


def dose_rows(k, name, cid, aid, v):
    sid = v["PUBCHEM_SID"]
    for field, val in v.items():
        if not val:
            continue
        hit = re.fullmatch(r"Activity_at_([.0-9]+)uM_\(%\)(?:_TEST(\d+))?", field)
        other = re.fullmatch(r"Activity at ([.0-9]+) uM", field)
        fold = re.fullmatch(r"Fold Increase @([.0-9]+) uM Rep(\d+)", field)
        if not (hit or other or fold):
            continue
        if fold and v["Compound Library Unit"] != "uM":
            raise ValueError("mass units")
        value = e.number(val)
        qual = fold or hit or other
        dose = e.number(qual[1])
        yield {
            "key": k,
            "name": name,
            "cid": cid,
            "sid": sid,
            "aid": aid,
            "column": field,
            "run": (qual[2] or "") if not other else "",
            "nominal_uM": dose,
            "units": "fold" if fold else "score (%)",
            "value": value,
            "viability": v.get(field.replace("Fold Increase", "Pct_Viability"), "")
            if fold
            else "",
            "source_call": v["PUBCHEM_ACTIVITY_OUTCOME"],
        }


def inspect(data, groups, check):
    matched = e.index(e.rows(BASE / "materials.csv"), ("aid", "sid"))
    signals = {
        (r["key"], r["panel"])
        for r in data
        if r["any_active"] == "1" or r["follow_only"] == YES or r["outcome"] == YES
    }
    lookup = defaultdict(set)
    for panel, test in TESTS.items():
        for i in test + FOLLOW[panel]:
            lookup[i].add(panel)
    details = []
    curves = []
    for (aid, cid), records in sorted(groups.items()):
        if aid not in lookup:
            continue
        for v in records:
            sid = v["PUBCHEM_SID"]
            u = matched[str(aid), sid]
            k = u["key"]
            (panel,) = lookup[aid]
            if (k, panel) not in signals and active(v) != YES:
                continue
            name = u["name"]
            curves.extend(dose_rows(k, name, cid, aid, v))

            def first(*cols, v=v):
                return next((v[c] for c in cols if c in v), "")

            details.append(
                {
                    "panel": panel,
                    "name": name,
                    "key": k,
                    "form": u["status"],
                    "cid": cid,
                    "sid": sid,
                    "aid": aid,
                    "role": "required" if aid in TESTS[panel] else "support",
                    "call": v["PUBCHEM_ACTIVITY_OUTCOME"],
                    "direction": first("Phenotype"),
                    "qualifier": first("AC50_Qualifier", "AbsAC35_Qualifier"),
                    "ac50_or_ac35_uM": first("AC50_uM", "AbsAC35_uM", "Potency"),
                    "ac_type": next(
                        (c for c in ("AC50_uM", "AbsAC35_uM", "Potency") if c in v), ""
                    ),
                    "max_dose_uM": first("Max_Concentration_uM"),
                    "readings": "|".join(replications(v)),
                    "average": first(
                        "PS_Inh_2uM", "PS_Act_2uM", "%Inhibition at 10 uM"
                    ),
                    "measurements": first("PS_Inh_N", "PS_Act_N"),
                    "peak_fold": first("Max Fold Increase"),
                    "fold_level": first("Conc @Max Fold Increase"),
                    "compound_units": first("Compound Library Unit"),
                    "membrane": first("PM_Intensity"),
                    "total": first("Total_Intensity"),
                    "url": f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}#sid={sid}",
                }
            )
    e.save(BASE / "signals.csv", details, check)
    e.save(BASE / "curves.csv", curves, check)
    return details, curves


def main(check):
    data = e.rows(BASE / "results.csv")
    groups = assays(e.rows(BASE / "materials.csv"))
    print(consolidate(data, check))
    inspect(data, groups, check)


if __name__ == "__main__":
    main(e.checkarg())
