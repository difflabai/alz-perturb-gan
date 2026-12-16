"""Screen ChEMBL descriptions and assay coverage only. No numerical activities."""

import argparse
import csv
import gzip
import hashlib
import io
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from screen import compile_patterns, topics

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
COUNT = 1970438


def open_db(f):
    db = sqlite3.connect(f.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("pragma mmap_size=4294967296")
    if not db.execute("select 1 from version where name='ChEMBL_37'").fetchone():
        raise ValueError("Expected release 37")
    return db


def read(name):
    path = BASE / name
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def emit(name, rows, check, fields=None):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=fields or list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    raw = s.getvalue().encode("utf8")
    path = BASE / name
    if check:
        saved = path.read_bytes()
        if (gzip.decompress(saved) if name.endswith(".gz") else saved) != raw:
            raise ValueError(name)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if name.endswith(".gz") else raw)


def scan(job):
    f, study, lo, hi = job
    db = open_db(f)
    rules = compile_patterns(study)
    hits = []
    n = 0
    for code, text in db.execute(
        "select assay_id, description from assays where assay_id >= ? and assay_id < ? order by assay_id",
        (lo, hi),
    ):
        n += 1
        tags = topics(rules, text or "")
        if tags:
            hits.append((code, "|".join(tags)))
    db.close()
    return n, hits


def search(f, study, jobs):
    chunks = [(f, study, lo, lo + 50000) for lo in range(0, 2700000, 50000)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        reports = list(pool.map(scan, chunks))
    if sum(x for x, _ in reports) != COUNT:
        raise ValueError("assay census changed")
    return [row for _, rows in reports for row in rows]


def identities(db, source):
    rows = []
    forms = {}
    for r in source:
        parents = list(
            db.execute(
                """select s.molregno,d.chembl_id,h.parent_molregno
   from compound_structures s join molecule_dictionary d on d.molregno=s.molregno
   left join molecule_hierarchy h on h.molregno=s.molregno
   where s.standard_inchi_key=?""",
                (r["inchikey"],),
            )
        )
        if len(parents) > 1:
            raise ValueError("ambiguous InChIKey")
        status = "not in release"
        codes = []
        identity = ""
        if parents:
            mol, identity, parent = parents[0]
            if parent != mol:
                status = "hierarchy absent" if parent is None else "matched a nonparent"
            else:
                status = "exact parent"
                for sub, chem in db.execute(
                    """select h.molregno,d.chembl_id from molecule_hierarchy h
      join molecule_dictionary d on d.molregno=h.molregno
      where h.parent_molregno=? order by d.chembl_id""",
                    (parent,),
                ):
                    if sub in forms:
                        raise ValueError("ambiguous parent")
                    forms[sub] = (r["key"], identity, chem)
                    codes.append(chem)
        rows.append(
            {
                "key": r["key"],
                "name": r["name"],
                "panel": r["group"],
                "inchikey": r["inchikey"],
                "registered": identity,
                "identity": status,
                "forms": "|".join(codes),
            }
        )
    return rows, forms


def collect(f, study, jobs, check):
    db = open_db(f)
    hits = search(f, study, jobs)
    print(study, COUNT, len(hits), "assays", flush=True)
    emit("tags.csv.gz", [{"assay_id": i, "tags": t} for i, t in hits], check)
    ids, forms = identities(db, read("../extended/enrolled.csv"))
    emit("identities.csv.gz", ids, check)
    target = {r["key"] for r in read("../parent_levels/current.csv")}
    links = []
    ass = []
    for code, tags in hits:
        (
            ch,
            doc,
            doi,
            pmid,
            year,
            kind,
            org,
            cell,
            tissue,
            txt,
            tid,
            src,
            doc_type,
            test,
        ) = db.execute(
            """select a.chembl_id,d.chembl_id,d.doi,d.pubmed_id,d.year,a.assay_type,a.assay_organism,a.assay_cell_type,a.assay_tissue,a.description,a.tid,a.src_id,d.doc_type,a.assay_test_type
   from assays a left join docs d on d.doc_id=a.doc_id where a.assay_id=?""",
            (code,),
        ).fetchone()
        keys = set()
        tested = set()
        n = 0
        for aid, sub, typ, units in db.execute(
            """select activity_id,molregno,standard_type,standard_units from activities where assay_id=? order by activity_id""",
            (code,),
        ):
            tested.add(sub)
            n += 1
            if sub not in forms:
                continue
            k, parent, form = forms[sub]
            links.append(
                {
                    "assay": ch,
                    "activity": aid,
                    "key": k,
                    "parent": parent,
                    "material": form,
                    "endpoint": typ,
                    "units": units,
                }
            )
            keys.add(k)
        ass.append(
            {
                "assay": ch,
                "assay_id": code,
                "document": doc,
                "doi": doi,
                "pmid": pmid,
                "year": year,
                "doc_type": doc_type,
                "topics": tags,
                "kind": kind,
                "system": test,
                "organism": org,
                "cell": cell,
                "tissue": tissue,
                "target_id": tid,
                "source": src,
                "activities": n,
                "materials": len(tested),
                "enrolled": len(keys),
                "current": len(keys & target),
                "description_sha256": hashlib.sha256(
                    (txt or "").encode("utf8")
                ).hexdigest(),
            }
        )
    print(
        study,
        "forms",
        len(forms),
        "measurements",
        len(links),
        "study medicines",
        len({x["key"] for x in links} & target),
        flush=True,
    )
    emit("assays.csv.gz", ass, check)
    emit("overlap.csv.gz", links, check)
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("database", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    (study,) = {r["study"] for r in read("../active_parent/plans.csv")}
    collect(a.database, study, a.jobs, not a.write)
