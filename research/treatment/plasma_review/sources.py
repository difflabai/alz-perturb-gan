"""Rebuild the cross-project search and database audit from the pinned releases."""

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

from cohort import ROOT, lab, save, scope, selected


def groups(roots):
    data = defaultdict(list)
    for root in roots:
        import json

        study = json.loads((root / "repurpose/freeze.json").read_text())["study"]
        en = lab.index(
            r
            for r in lab.read(root / "extended/enrolled.csv")
            if r["group"] in ("original", "added")
        )
        limits = lab.index(lab.read(root / "media_limits/limits.csv"))
        for row in lab.read(root / "available_peaks/current.csv"):
            key = row["key"]
            r = en[key]
            data[key].append(
                (
                    study,
                    r,
                    selected(row, r),
                    limits[key]["question"] == "need a blood study",
                )
            )
    if sum(map(len, data.values())) != 1051:
        raise ValueError("Snapshot")
    for key, values in sorted(data.items()):
        study, r, active, _priority = values[0]
        if (
            len({s for s, *rest in values}) != len(values)
            or len({(a["inchikey"], a["name"], take) for s, a, take, p in values}) != 1
        ):
            raise ValueError(key)
        who = lambda j, values=values: "|".join(
            sorted(s for s, a, take, p in values if not j or p)
        )
        yield (
            {
                "name": r["name"],
                "key": key,
                "inchikey": r["inchikey"],
                "studies": who(0),
                "priority": int(any(v[3] for v in values)),
                "pair_missing_peak": who(1),
            },
            r,
            active,
        )


def references(pairs, workbook, second):
    import openpyxl

    sys.path.insert(0, str(ROOT / "coverage"))
    import reference

    if (
        hashlib.sha256(workbook.read_bytes()).hexdigest()
        != "6b7681c4cc51670740ca8a20a6317927e47fe3672ae768b5ac4ab2512f06c640"
    ):
        raise ValueError("S Data 2")
    doc = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    first = defaultdict(list)
    for row, z in enumerate(doc["S Data 2"].values, 1):
        if row >= 4:
            first[z[3]].append((row, z))
    doc.close()
    raw = reference.extract(second)
    for drug, r, active in pairs:
        if not (r["total_1"] and r["total_2"]) and r["name"] != "amiloride":
            continue
        k = r["inchikey"]
        ((row, f),) = first[k]
        if f[2] or f[13] != "=" or f[16]:
            raise ValueError("First form or binding")
        out = {
            "name": drug["name"],
            "key": drug["key"],
            "inchikey": k,
            "sheet_row": row,
            "drugcentral": f[0],
            "first_name": f[1],
            "total_source": f[10],
            "total_1": f[11],
            "binding_source": f[12],
            "bound_1": f[14],
            "free_1": f[15],
        }
        if r["total_2"]:
            (s,) = raw[k]
            if r["id_2"] != s["#ID"]:
                raise ValueError("Second identity")
            out.update(
                edrug_id=s["#ID"],
                second_name=s["Name"],
                listed_routes=s["Route"],
                peak=s["Cmax"],
                unit=s["Cmax_unit"],
                bound_2=s["PPB(percentage)"],
            )
        else:
            out.update(
                dict.fromkeys(
                    [
                        "edrug_id",
                        "second_name",
                        "listed_routes",
                        "peak",
                        "unit",
                        "bound_2",
                    ],
                    "",
                )
            )
        yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("workbook", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument(
        "roots", type=lambda r: Path(r).resolve() / "research/treatment", nargs=3
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    records = list(groups(a.roots))
    subset = [r for r, _, active in records if active]
    scope(lab.index(lab.read("available_peaks/current.csv")), subset)
    save("scope.csv", subset, not a.write)
    save("database.csv", list(references(records, a.workbook, a.second)), not a.write)
