"""Check ChEMBL exposure annotations for exact compounds and report only as leads."""

import argparse
import sqlite3
from pathlib import Path

from tables import cross, projects, rows, save

SQL = """select m.key,m.name,m.code,a.activity_id,a.standard_type,a.standard_relation,a.standard_value,a.standard_units,a.type,a.relation,a.value,a.units,a.standard_flag,a.data_validity_comment,a.potential_duplicate,q.chembl_id as assay,q.assay_organism,q.assay_type,q.description,q.assay_tax_id, d.chembl_id as document,d.doi,d.pubmed_id,d.year,d.title
 from want m cross
 join activities a indexed by fk_act_molregno on a.molregno=m.molregno
 join assays q on a.assay_id=q.assay_id
 join docs d on d.doc_id=a.doc_id
where (q.assay_tax_id=9606
 or q.assay_tax_id is null) and (a.standard_type like '%cmax%'
 or a.standard_type like '%ppb%'
 or a.standard_type like '%bound%'
 or a.standard_type like 'fu%'
 or a.standard_type in ('Plasma protein binding','Binding to plasma proteins')
 or (q.assay_type='A' and (q.description like '%plasma%bind%'
 or q.description like '%free%fraction%'
 or q.description like '%unbound%fraction%'
 or q.description like '% Cmax%'
 or q.description like '%peak plasma%'))) order by m.key,a.activity_id"""


def extract(path, base, check):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    seen = cross(base)
    need = set()
    for p in projects(base).values():
        need |= {
            x["key"]
            for x in rows(p / "parent_levels/current.csv")
            if x["gap"] in {"blood", "uncertain"}
        }
    db.execute(
        "create temp table want(molregno primary key,key text,gap text,code text,name text)"
    )
    mw = {}
    for k, (name, struct, forms) in sorted(seen.items()):
        record = db.execute(
            """select c.standard_inchi_key,p.mw_freebase from molecule_dictionary m
           join compound_structures c on m.molregno=c.molregno
           join compound_properties p on p.molregno=m.molregno where m.chembl_id=?""",
            (k,),
        ).fetchone()
        if record is None or struct != record[0]:
            raise ValueError("mismatch " + k)
        mw[k] = record[1]
        for form in forms.split("|"):
            r = db.execute(
                "insert into want select molregno,?,?,?,? from molecule_dictionary where chembl_id=?",
                (k, "yes" if k in need else "no", form, name, form),
            )
            if r.rowcount != 1:
                raise ValueError("missing form")
    db.row_factory = sqlite3.Row
    evidence = []
    for v in db.execute(SQL):
        k = v["key"]
        candidate = v["standard_type"] == "fCmax"
        portal = "portal vein" in v["description"].casefold()
        group = v["standard_units"]
        peak = None
        if (
            candidate
            and not portal
            and v["standard_relation"] == "="
            and v["standard_value"] > 0
        ):
            factor = {
                "ug ml-1": 1000 / mw[k],
                "mg/L": 1000 / mw[k],
                "uM": 1.0,
                "nmol/L": 0.001,
                "nM": 0.001,
            }[group]
            peak = v["standard_value"] * factor
        evidence.append(
            {
                "key": k,
                "name": v["name"],
                "form": v["code"],
                "assay": v["assay"],
                "activity": v["activity_id"],
                "kind": v["standard_type"],
                "relation": v["standard_relation"],
                "value": v["standard_value"],
                "units": group,
                "document": v["document"],
                "pmid": v["pubmed_id"],
                "doi": v["doi"],
                "organism": v["assay_organism"],
                "flag": v["standard_flag"],
                "validity": v["data_validity_comment"],
                "duplicate": v["potential_duplicate"],
                "blood_gap": k in need,
                "cmax": candidate,
                "portal": portal,
                "mass": mw[k],
                "lead_uM": peak,
                "usable": False,
            }
        )
    db.close()
    save("annotation.csv.gz", evidence, check)
    focus = [r for r in evidence if r["blood_gap"] or r["cmax"]]
    save("focus.csv", focus, check)
    counts = {}
    for name, seq in [
        ("all", evidence),
        ("blood", [r for r in evidence if r["blood_gap"]]),
        ("free", [r for r in evidence if r["cmax"]]),
        ("both", [r for r in evidence if r["cmax"] and r["blood_gap"]]),
    ]:
        counts[name] = {
            "records": len(seq),
            "drugs": len({x["key"] for x in seq}),
            "assays": len({x["assay"] for x in seq}),
            "documents": len({x["document"] for x in seq}),
        }
    save("database.json", counts, check)
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("database", type=Path)
    p.add_argument("root", nargs=3, type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    extract(args.database, args.root, not args.write)
