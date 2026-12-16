"""Extract attributed assay records without borrowing potency or calls by name."""

import argparse
import csv
import gzip
import math
from pathlib import Path

from catalogue import emit, open_db, read
from design import AID, e


def outputs(chem, folder, check):
    db = open_db(chem)
    tests = []
    for r in read("selected.csv"):
        a = db.execute(
            """select a.chembl_id,d.chembl_id,t.standard_relation,t.standard_value,
        t.standard_upper_value,t.standard_text_value,t.activity_comment,t.data_validity_comment,
        t.potential_duplicate,t.standard_type,t.standard_units,c.mw_freebase
    from activities t join assays a on a.assay_id=t.assay_id
    join molecule_dictionary d on d.molregno=t.molregno
    join molecule_hierarchy h on h.molregno=d.molregno
    left join compound_properties c on c.molregno=h.parent_molregno
    where t.activity_id=?""",
            (r["activity"],),
        ).fetchone()
        if (a[0], a[1], a[9] or "", a[10] or "") != (
            r["assay"],
            r["material"],
            r["endpoint"],
            r["units"],
        ):
            raise ValueError("selection changed")
        r.update(
            relation=a[2],
            value=a[3],
            upper=a[4],
            text=a[5],
            comment=a[6],
            quality=a[7],
            possible_duplicate=a[8],
            parent_mass=a[11],
        )
        tests.append(r)
    emit("assay_results.csv", tests, check)
    source = folder / f"{AID}.csv.gz"
    if (
        e.digest(source)
        != "834d1e5fc9d253914625715e4db398f12d82a60555c9f1c0c7a0a2a02a7471cf"
    ):
        raise ValueError("wrong release")
    materials = {r["sid"]: r for r in read("materials.csv")}
    details = []
    series = []
    with gzip.open(source, "rt", newline="") as f:
        data = csv.DictReader(f)
        doses = [
            (x, float(x.split()[-2]))
            for x in data.fieldnames
            if x.startswith("Activity at ") and x.endswith(" uM")
        ]
        if len(doses) != 25 or sorted(doses, key=lambda x: x[1]) != doses:
            raise ValueError("unexpected grid")
        for row in data:
            if not row["PUBCHEM_RESULT_TAG"].isdigit():
                continue
            sid = row["PUBCHEM_SID"]
            mid = materials.get(sid, {})
            if mid and (
                row["PUBCHEM_CID"],
                row["PUBCHEM_EXT_DATASOURCE_SMILES"],
                row["PUBCHEM_RESULT_TAG"],
            ) != (mid["cid"], mid["smiles"], mid["row"]):
                raise ValueError("identity mismatch")
            flags = row["Excluded_Points"].split()
            raw = [(u, row[col]) for col, u in doses if row[col]]
            if (
                len(raw) != 11
                or len(flags) not in (0, len(raw))
                or set(flags) - {"0", "1"}
            ):
                raise ValueError("check exclusion map")
            arch = db.execute(
                """select t.activity_id,s.standard_inchi_key,t.activity_comment,t.standard_type,t.standard_relation,t.standard_value,t.standard_units
    from compound_records c join activities t on t.record_id=c.record_id
    join assays a on a.assay_id=t.assay_id
    left join compound_structures s on s.molregno=t.molregno
    where a.chembl_id='CHEMBL2114777' and c.src_compound_id=?""",
                (sid,),
            ).fetchall()
            if len(arch) > 1:
                raise ValueError("ambiguous substance")
            a = arch[0] if arch else [""] * 7
            archived = (
                "missing"
                if not arch
                else "unverified"
                if not mid
                else "same"
                if a[1] == mid["form_key"]
                else "different structure"
            )
            if mid and (str(a[0]), a[1] or "") != (
                mid["archived_id"],
                mid["archived_structure"],
            ):
                raise ValueError("changed source")
            details.append(
                {
                    "sid": sid,
                    "cid": row["PUBCHEM_CID"],
                    "key": mid.get("key"),
                    "status": mid.get("status"),
                    "call": row["PUBCHEM_ACTIVITY_OUTCOME"],
                    "phenotype": row["Phenotype"],
                    "curve": row["Fit_CurveClass"],
                    "excluded": row["Excluded_Points"],
                    "n": len(raw),
                    "archive": archived,
                    "activity": a[0],
                    "comment": a[2],
                    "chembl_type": a[3] if archived == "same" else "",
                    "relation": a[4] if archived == "same" else "",
                    "value": a[5] if archived == "same" else "",
                    "units": a[6] if archived == "same" else "",
                }
            )
            for i, (u, y) in enumerate(raw):
                if not math.isfinite(float(y)):
                    raise ValueError("nonfinite response")
                series.append(
                    {
                        "sid": sid,
                        "index": i + 1,
                        "level_uM": u,
                        "percent": y,
                        "excluded": flags[i] if flags else "",
                    }
                )
    db.close()
    if (
        len({r["sid"] for r in details}) != len(details)
        or len(details) != 461
        or sum(r["archive"] != "missing" for r in details) != 272
    ):
        raise ValueError("different substance coverage")
    emit("submissions.csv", details, check)
    emit("series.csv.gz", series, check)
    print(e.STUDY, len(details), len(series), len(tests))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("chembl", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    outputs(a.chembl, a.folder, not a.write)
