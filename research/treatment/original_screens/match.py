"""Identify tested materials without importing any observation columns."""

import argparse
import csv
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

from obtain import BASE, PANEL, STUDY
from structures import MD5

ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "shared_tests"))
import eligibility as e

TESTS = {
    "copd": {"airway": [720511], "quantity": [1224863]},
    "osteo": {"bone": [588674]},
    "alz": {"tau": [1468, 1460, 1463], "translation": [1285, 1006]},
}[STUDY]
# RDKit canonical fragments. No second active ingredient, covalent change,
# co-drug, broad stripping or stereoisomer substitution.
COUNTERIONS = {
    "Cl",
    "Br",
    "I",
    "[Cl-]",
    "[Br-]",
    "[I-]",
    "[Na+]",
    "[K+]",
    "[Ca+2]",
    "[Mg+2]",
    "O",
    "CS(=O)(=O)O",
    "CS(=O)(=O)[O-]",
    "O=S(=O)(O)O",
    "O=S(=O)([O-])O",
    "O=S(=O)([O-])[O-]",
    "O=P(O)(O)O",
    "O=P([O-])(O)O",
    "O=P([O-])([O-])O",
    "CC(=O)O",
    "CC(=O)[O-]",
    "O=C(O)C(=O)O",
    "O=C(O)/C=C/C(=O)O",
    "O=C(O)/C=C\\C(=O)O",
    "O=C(O)C(F)(F)F",
    "O=C(O)C(O)C(O)C(=O)O",
    "O=C(O)CCC(=O)O",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "O=[N+]([O-])O",
    "Cc1ccc(S(=O)(=O)O)cc1",
    "O=S(=O)(O)c1ccccc1",
    "COS(=O)(=O)[O-]",
    "O=CO",
    "O=C(O)CC(O)C(=O)O",
    "O=S(=O)([O-])c1ccccc1",
    "CC(O)C(=O)O",
}


def registries():
    enrolled = e.index(e.rows("extended/enrolled.csv"))
    current = e.index(e.rows("parent_levels/current.csv"))
    outside = e.index(
        e.rows("wider_plates/drugs.csv.gz", ["key", "inchikey", "on_hold", "levels"])
    )
    if set(outside) & set(current) or set(outside) | set(current) != set(enrolled):
        raise ValueError("different drug library")
    for k, r in enrolled.items():
        if not r["inchikey"]:
            raise ValueError(k)
        if k in current:
            hold = current[k]["gap"] == "material"
        else:
            u = outside[k]
            if r["inchikey"] != u["inchikey"]:
                raise ValueError(k)
            hold = int(u["on_hold"]) > 0 and int(u["levels"]) == 0
        r["hold"] = int(hold)
    return enrolled, current


def chem_map(path, enrolled):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    if not db.execute("select name from version where name='ChEMBL_37'").fetchone():
        raise ValueError("release")
    byik = e.index(enrolled.values(), ("inchikey",))
    forms = {ik: (r["key"], "", "") for ik, r in byik.items()}
    for ik, r in byik.items():
        for parent, form, tested in db.execute(
            """select d.chembl_id,v.chembl_id,g.standard_inchi_key
        from compound_structures s join molecule_dictionary d on d.molregno=s.molregno
        join molecule_hierarchy h on h.parent_molregno=s.molregno
        join compound_structures g on g.molregno=h.molregno
        join molecule_dictionary v on v.molregno=h.molregno
        where s.standard_inchi_key=? order by v.chembl_id""",
            (ik,),
        ):
            if not tested:
                continue
            if tested in byik and tested != ik:
                # A salt that is enrolled in its own right cannot also expand the parent.
                continue
            if tested in forms and forms[tested][0] != r["key"]:
                raise ValueError("ambiguous registered form " + tested)
            forms[tested] = (r["key"], parent, form)
    db.close()
    return forms


def salt_matches(mol, parent):
    pieces = Chem.GetMolFrags(mol, asMols=True)
    if len(pieces) < 2:
        return False
    kept = [m for m in pieces if Chem.MolToSmiles(m) not in COUNTERIONS]
    if len(kept) != 1:
        return False
    part = kept[0]
    neutral = rdMolStandardize.Uncharger().uncharge(part)
    return parent in (Chem.MolToInchiKey(part), Chem.MolToInchiKey(neutral))


def matches(cache, forms, enrolled):
    result = {}
    with (cache / "sample.tsv").open() as f, rdBase.BlockLogs():
        for cid, inchi, ik in csv.reader(f, delimiter="\t"):
            if ik not in forms:
                continue
            k, ch_parent, ch_test = forms[ik]
            target = enrolled[k]["inchikey"]
            if ik == target:
                status = "exact"
            else:
                mol = Chem.MolFromInchi(inchi)
                status = (
                    "salt"
                    if mol
                    and Chem.MolToInchiKey(mol) == ik
                    and salt_matches(mol, target)
                    else "exclude"
                )
            if cid in result:
                raise ValueError(cid)
            result[cid] = {
                "key": k,
                "inchikey": target,
                "form_key": ik,
                "registered_parent": ch_parent,
                "registered_form": ch_test,
                "match": status,
                "inchi": inchi,
            }
    return result


def select(folder, cache, aids, matched, enrolled):
    out = []
    stats = []
    checks = {}
    fingerprints = {}
    submissions = {}
    with rdBase.BlockLogs():
        for aid in aids:
            seen = set()
            cids = set()
            ids = set()
            n = missing = unknown = 0
            with (cache / f"{aid}.tsv").open() as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    cid = row["cid"]
                    sid = row["sid"]
                    if sid in seen or not sid:
                        raise ValueError((aid, sid))
                    seen.add(sid)
                    n += 1
                    if not cid:
                        missing += 1
                        continue
                    cids.add(cid)
                    if cid not in matched:
                        continue
                    chemical = matched[cid]
                    k = chemical["key"]
                    sm = row["smiles"]
                    if sm not in checks:
                        mol = Chem.MolFromSmiles(sm)
                        checks[sm] = Chem.MolToInchiKey(mol) if mol else ""
                    drawn = checks[sm]
                    if submissions.setdefault(sid, cid) != cid:
                        raise ValueError("changed substance")
                    status = chemical["match"]
                    if (
                        status == "exclude"
                        or drawn != chemical["form_key"]
                        or (status == "exact" and "." in sm)
                    ):
                        status = "review"
                        unknown += 1
                    elif enrolled[k]["hold"]:
                        status = "hold"
                    else:
                        ids.add(k)
                    out.append(
                        dict(
                            aid=aid,
                            **row,
                            name=enrolled[k]["name"],
                            group=enrolled[k]["group"],
                            **chemical,
                            derived=drawn,
                            status=status,
                        )
                    )
            path = folder / f"{aid}.csv.gz"
            fingerprint = e.digest(path)
            source = fingerprints.setdefault(fingerprint, aid)
            stats.append(
                {
                    "aid": aid,
                    "rows": n,
                    "unique_cids": len(cids),
                    "missing_cid": missing,
                    "matched_keys": len(ids),
                    "review_rows": unknown,
                    "identical_to": source if source != aid else "",
                    "sha256": fingerprint,
                    "identifiers_sha256": e.digest(cache / f"{aid}.tsv"),
                }
            )
    return out, stats


ENDPOINTS = {
    "airway": (
        "Airway ion transport",
        "Active at 7.58 µM and at least 8% in both CFTR measurements in cells with F508del",
    ),
    "quantity": ("CFTR production", "Active in the HeLa CFTR production screen"),
    "bone": (
        "Bone cell reporter",
        "Active at 12.46 µM with all four Shn3 reporter values at least 75%",
    ),
    "tau": (
        "Tau aggregation",
        "Same substance inhibits in both tau measurements with an inactive optical control",
    ),
    "translation": (
        "Amyloid precursor reporter",
        "Active at 2 µM with more than 45% mean inhibition and inactive luciferase control for the same compound",
    ),
}


def path(panel):
    return ROOT.parent / "rounds" / ("2026-12-16-library-" + panel)


def rounds(panel, eligible, selected, check):
    if not selected:
        if path(panel).exists():
            raise ValueError("unexpected lists")
        return
    title, definition = ENDPOINTS[panel]
    info = {
        "title": f"{e.LABEL} · {title}",
        "endpoint": definition + ".",
        "design": f"Retrospective, exact matches. Ten choices per method from {len(eligible)} previously scored drugs. The models predicted gene changes. This test measures a different property. It cannot show a health benefit.",
        "source": "research/treatment/original_screens/PLAN.md",
    }
    e.public(path(panel) / "round.json", info, check)
    e.public(path(panel) / "picks.json", selected, check)


def libraries(links):
    for panel, aids in TESTS.items():
        for population in ("exact", "including salts"):
            eligible = defaultdict(set)
            for r in links:
                if int(r["aid"]) not in aids:
                    continue
                if r["status"] != "exact" and (
                    population == "exact" or r["status"] != "salt"
                ):
                    continue
                sid = r["sid"] if panel == "tau" else ""
                eligible[(r["key"], r["cid"], sid)].add(int(r["aid"]))
            tested = defaultdict(list)
            for (k, cid, sid), found in sorted(eligible.items()):
                if found == set(aids):
                    tested[k].append((cid, sid))
            yield panel, population, tested


def lock(links, enrolled, current, check):
    ranks, families, original = e.inputs()
    prev = defaultdict(set)
    for b in e.rows("cell_checks/comparison.csv", ["key", "panel"]):
        prev[b["key"]].add(b["panel"])
    univ = e.index(e.rows("repurpose/universe.csv"))
    cards = []
    picks = {}
    summary = []
    for panel, population, tested in libraries(links):
        eligible = sorted(set(tested) & set(ranks))
        selected = e.pick(ranks, original, eligible) if len(eligible) >= 20 else {}
        picks.setdefault(panel, {})[population] = selected
        if population == "exact":
            rounds(panel, eligible, selected, check)
        for k, pairs in sorted(tested.items()):
            if k in ranks and (
                families[k]["inchikey"] != enrolled[k]["inchikey"]
                or enrolled[k]["hold"]
            ):
                raise ValueError(k)
            cards.append(
                {
                    "panel": panel,
                    "pool": population,
                    "key": k,
                    "name": enrolled[k]["name"],
                    "group": enrolled[k]["group"],
                    "registered_key": enrolled[k]["inchikey"],
                    "cids": "|".join(sorted({v[0] for v in pairs})),
                    "same_sid": "|".join(sorted({v[1] for v in pairs})),
                    "listed": int(k in current),
                    "incomplete": int(
                        k in current and current[k]["result"] == "Too little data"
                    ),
                    "previous_cells": "|".join(sorted(prev[k])),
                    "prior_rna": univ.get(k, {}).get("prior_rna", ""),
                    "prior_tau": univ.get(k, {}).get("prior_tau", ""),
                    "ranked": int(k in ranks),
                    "family": families[k]["family"] if k in ranks else "",
                    "original": "|".join(m for m, v in original.items() if k in v),
                    "selected": "|".join(m for m, v in selected.items() if k in v),
                }
            )
        summary.append(
            {
                "panel": panel,
                "pool": population,
                "matched": len(tested),
                "listed": len(set(current) & set(tested)),
                "incomplete": sum(
                    current[k]["result"] == "Too little data"
                    for k in current
                    if k in tested
                ),
                "ranked": len(eligible),
                "families": len({families[k]["family"] for k in eligible}),
                "prior_cells": sum(bool(prev[k]) for k in eligible),
                "all_tens": len(set().union(*selected.values())),
                "methods": len(selected),
            }
        )
    e.public(BASE / "picks.json", picks, check)
    e.save(BASE / "overlap.csv", cards, check)
    e.save(BASE / "libraries.csv", summary, check)
    return summary


def main(folder, cache, db, check):
    enrolled, current = registries()
    forms = chem_map(db, enrolled)
    matched = matches(cache, forms, enrolled)
    aids = PANEL[STUDY]
    links, stats = select(folder, cache, aids, matched, enrolled)
    e.save(BASE / "materials.csv", links, check)
    e.save(BASE / "files.csv", stats, check)
    e.public(
        BASE / "sources.json",
        {
            "pubchem": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz",
            "md5": MD5,
            "chembl": "ChEMBL_37",
            "rdkit": rdBase.rdkitVersion,
            "plan": e.digest(BASE / "PLAN.md"),
            "ranks": e.digest(ROOT / "repurpose/rankings.csv"),
            "library": e.digest(ROOT / "extended/enrolled.csv"),
            "previous_cells": e.digest(ROOT / "cell_checks/comparison.csv"),
            "screen_materials": e.digest(BASE / "materials.csv"),
        },
        check,
    )
    summary = lock(links, enrolled, current, check)
    for r in summary:
        print(
            r["panel"], r["pool"], r["matched"], r["listed"], r["ranked"], r["methods"]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("chembl", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    main(a.folder, a.cache, a.chembl, not a.write)
