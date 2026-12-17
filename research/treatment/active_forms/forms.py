"""Cross-check product links, preserving human and active-form provenance."""

import argparse
import csv
import hashlib
import io
import sqlite3
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    import gzip

    path = HERE / name
    with (
        gzip.open(path, "rt", encoding="utf-8", newline="")
        if str(path).endswith(".gz")
        else path.open("r", encoding="utf-8", newline="")
    ) as f:
        return list(csv.DictReader(f))


def save(name, rows, verify):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    file = HERE / name
    if verify:
        if file.read_bytes() != s.getvalue().encode():
            raise ValueError(name)
    else:
        file.write_bytes(s.getvalue().encode())


def catalog(db):
    if not db.execute("select 1 from version where name='ChEMBL_37'").fetchone():
        raise ValueError("version")
    return db.execute("""
    select p.chembl_id,p.pref_name,p.prodrug,'active',a.chembl_id,a.pref_name,s.standard_inchi_key,'','',p.chembl_id
    from molecule_hierarchy h join molecule_dictionary p on h.parent_molregno=p.molregno
    join molecule_dictionary a on h.active_molregno=a.molregno
    left join compound_structures s on s.molregno=a.molregno
    where h.molregno=h.parent_molregno and h.parent_molregno<>h.active_molregno
    union all
    select p.chembl_id,p.pref_name,p.prodrug,'human',a.chembl_id,a.pref_name,
           s.standard_inchi_key,t.met_id,t.met_conversion,v.chembl_id
    from metabolism t
    join compound_records r on r.record_id=t.drug_record_id
    join molecule_hierarchy ph on ph.molregno=r.molregno
    join molecule_dictionary p on ph.parent_molregno=p.molregno
    left join compound_records u on u.record_id=t.substrate_record_id
    left join molecule_dictionary v on u.molregno=v.molregno
    join compound_records e on e.record_id=t.metabolite_record_id
    join molecule_dictionary a on e.molregno=a.molregno
    left join compound_structures s on s.molregno=a.molregno
    where t.organism='Homo sapiens' and t.tax_id=9606
    order by 1,4,5,8 """).fetchall()


def drug3d(folder):
    from rdkit import Chem, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize as std

    for f, h in {
        "e-Drug3D_2118.zip": "b7e2f358a7fb5d7c73e74ef8f75f681fe0e6e5aa75ba5d73556fb283d892e45b",
        "e-Drug3D_2118_PK.csv": "a66c67d8f4cceb63f8d3fbb2af9cba6aebab5a41cc20c1096668e2158ec4c45d",
    }.items():
        if hashlib.sha256((folder / f).read_bytes()).hexdigest() != h:
            raise ValueError(f)
    with (folder / "e-Drug3D_2118_PK.csv").open(encoding="latin1") as f:
        reader = csv.reader(f, delimiter=";", quoting=csv.QUOTE_NONE)
        cols = [x.strip() for x in next(reader)]
        rows = {
            r[0].strip(): dict(zip(cols, [x.strip() for x in r], strict=True))
            for r in reader
        }
    with (
        zipfile.ZipFile(folder / "e-Drug3D_2118.zip") as z,
        z.open("e-Drug3D_2118.sdf") as f,
        rdBase.BlockLogs(),
    ):
        for m in Chem.ForwardSDMolSupplier(f):
            if m is None:
                continue
            q = rows[m.GetProp("ID").strip()]
            try:
                p = std.Uncharger().uncharge(std.FragmentParent(m))
                Chem.SanitizeMol(p)
                key = Chem.MolToInchiKey(p)
            except (ValueError, RuntimeError):
                continue
            if len(key) != 27:
                continue
            if "structure" in q:
                raise ValueError("duplicate ID")
            q["structure"] = key
    forward = {(i, j) for i, q in rows.items() for j in q["Has_a_Metabolite"].split()}
    back = {(j, i) for i, q in rows.items() for j in q["Is_a_Metabolite"].split()}
    for i, j in sorted(forward | back):
        if i not in rows or j not in rows:
            raise ValueError((i, j))
        a = rows[i]
        if a["Year"] == "0" or a["Name"].startswith("M "):
            continue
        b = rows[j]
        yield (
            a.get("structure"),
            i,
            j,
            b.get("structure", ""),
            b["Name"],
            (i, j) in forward,
            (i, j) in back,
        )


def map_forms(path, folder, verify):
    panel = read("../cell_functions/identities.csv.gz")
    p = {r["key"]: r for r in panel if r["panel"] in {"original", "added"}}
    names = {r["key"]: r for r in read("../parent_levels/current.csv")}
    by_ik = {r["inchikey"]: r for r in panel}
    related = defaultdict(list)
    for r in panel:
        related[r["inchikey"][:14]].append(r["key"])
    if (
        len(by_ik) != len(panel)
        or p.keys() != names.keys()
        or any(r["key"] != r["registered"] for r in p.values())
    ):
        raise ValueError("roster")
    pk = {r["inchikey"]: r["key"] for r in p.values()}
    rows = []

    def add(
        key,
        origin,
        reference,
        form,
        form_name,
        structure,
        prodrug="",
        step="",
        substrate="",
    ):
        if key not in names:
            return
        mol = structure or ""
        link = by_ik.get(mol, {})
        status = (
            "no structure"
            if not mol
            else "same molecule"
            if mol == p[key]["inchikey"]
            else "exact"
            if link
            else "connectivity only"
            if related.get(mol[:14])
            else "no match"
        )
        rows.append(
            {
                "key": key,
                "name": names[key]["name"],
                "result": names[key]["result"],
                "origin": origin,
                "reference": reference,
                "form": form,
                "form_name": form_name or "",
                "structure": mol,
                "substrate": substrate,
                "step": step or "",
                "prodrug": prodrug,
                "match": status,
                "lab_key": link.get("key", ""),
                "lab_name": link.get("name", ""),
                "listed": int(mol in pk),
                "alternatives": "|".join(sorted(related.get(mol[:14], []))),
            }
        )

    with sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    ) as db:
        for (
            key,
            _,
            prodrug,
            source,
            form,
            name,
            structure,
            ref,
            conversion,
            substrate,
        ) in catalog(db):
            add(
                key,
                source,
                ref or key,
                form,
                name,
                structure,
                prodrug,
                conversion,
                substrate,
            )
    for parent, i, j, ik, name, up, down in drug3d(folder):
        if parent in pk:
            add(
                pk[parent],
                "e-Drug3D",
                i,
                j,
                name,
                ik,
                step="both" if up and down else "forward" if up else "back",
            )
    rows.sort(
        key=lambda r: (r["name"], r["structure"], r["origin"], str(r["reference"]))
    )
    save("links.csv", rows, verify)
    exact = [r for r in rows if r["match"] == "exact"]
    print(
        len(rows),
        "records",
        len({r["key"] for r in rows}),
        "inputs",
        len({(r["key"], r["lab_key"]) for r in exact}),
        "matches",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("chembl", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    map_forms(args.chembl, args.folder, not args.write)
