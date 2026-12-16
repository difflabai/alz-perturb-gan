"""Specify cell measurements and eligible drugs before viewing results."""

import argparse
import sys
from pathlib import Path

from catalogue import BASE, ROOT, emit, open_db, read

sys.path.insert(0, str(ROOT / "original_screens"))
import match
from identifiers import run
from match import e
from obtain import collect

AID = 651696
CHEM = "CHEMBL2114777"
LEVELS = {
    "copd": {
        1015343: ("Time to ease contraction of a human bronchus", None),
        1015350: ("Human bronchus, concentration for half effect", None),
        3270485: ("Time to relax a human bronchial ring", None),
        3599422: ("Human bronchus, inhibition with other drugs present", 0.01),
        700103: ("Bronchial challenge at two hours", None),
        700104: ("Bronchial challenge at 24 hours", None),
        5050979: ("Mouse immune cell migration after smoke extract and LPS", 1),
        5050966: ("Mouse immune cell migration toward smoke-exposed tissue medium", 1),
    },
    "osteo": {
        1111327: ("Calcification in human cells after 13 days", 10),
        909765: ("Reduced DNA synthesis in human bone-forming cells", None),
        909766: ("Reduced metabolic activity in human bone-forming cells", None),
        701999: ("Hip density in postmenopausal women", None),
        713727: ("Spine density in postmenopausal women", None),
        808292: ("Spine fractures in postmenopausal women", None),
        2363698: ("Growth inhibition in a human bone cancer line", None),
    },
    "alz": {
        4341404: ("Neurite growth in human SH-SY5Y cells after six days", 1),
        4433673: ("Neurite growth in human SH-SY5Y cells after three days", 10),
        4433661: ("Reduction in copper-induced tau phosphorylation", 10),
        870687: ("Amyloid beta 42 inhibition in SH-SY5Y cells", 100),
        1112877: ("Amyloid beta 38 inhibition in H4 cells", 10),
        1112879: ("Amyloid beta 40 inhibition in H4 cells", 10),
        1112881: ("Amyloid beta 42 inhibition in H4 cells", 10),
        5155216: ("Caspase after amyloid exposure in SH-SY5Y cells", None),
        6135743: ("Protein aggregation after amyloid exposure in SH-SY5Y cells", 100),
    },
}


def panel():
    return {"CHEMBL" + str(k): v for k, v in LEVELS[e.STUDY].items()}


def locked(chdb, folder, check=True):
    enrolled, current = match.registries()
    ranked, _wider, old = e.inputs()
    db = open_db(chdb)
    forms = match.chem_map(chdb, enrolled)
    matched = match.matches(folder, forms, enrolled)
    links, sources = match.select(folder, folder, [AID], matched, enrolled)
    if (
        sources[0]["rows"] != 461
        or sources[0]["unique_cids"] != 459
        or sources[0]["sha256"]
        != "834d1e5fc9d253914625715e4db398f12d82a60555c9f1c0c7a0a2a02a7471cf"
    ):
        raise ValueError("different PubChem version")
    chem = {
        str(sid): {"activity": n, "compound": k}
        for sid, n, k in db.execute(
            """select c.src_compound_id,t.activity_id,s.standard_inchi_key from activities t join compound_records c on c.record_id=t.record_id join assays a on t.assay_id=a.assay_id left join compound_structures s on s.molregno=t.molregno where a.chembl_id=?""",
            (CHEM,),
        )
    }
    if len(chem) != 272:
        raise ValueError("check ChEMBL materials")
    for r in links:
        archived = chem.get(r["sid"], {})
        r["archived_id"] = archived.get("activity")
        r["archived_structure"] = archived.get("compound")
        r["listed"] = int(r["key"] in current)
        r["ranked"] = int(r["key"] in ranked)
        r["missing"] = int(
            r["key"] in current and current[r["key"]]["result"] == "Too little data"
        )
    emit("materials.csv", links, check)
    all_assays = read("assays.csv.gz")
    by_id = {r["assay"]: r for r in all_assays}
    detailed = []
    for code, (outcome, dose) in panel().items():
        study = by_id[code]
        for r in read("overlap.csv.gz"):
            if r["assay"] != code:
                continue
            key = r["key"]
            item = enrolled[key]
            detailed.append(
                dict(
                    **r,
                    name=item["name"],
                    status=item["group"],
                    hold=item["hold"],
                    ranked=int(key in ranked),
                    listed=int(key in current),
                    incomplete=int(
                        key in current and current[key]["result"] == "Too little data"
                    ),
                    readout=outcome,
                    level_uM=dose,
                    organism=study["organism"],
                    doi=study["doi"],
                    pmid=study["pmid"],
                    document=study["document"],
                )
            )
    emit("selected.csv", detailed, check)
    # Rank only the original held-out pool without access to outcomes.
    pools = {}
    for label, allowed in (("exact", ("exact",)), ("with salts", ("exact", "salt"))):
        pool = sorted(
            {r["key"] for r in links if r["status"] in allowed and r["key"] in ranked}
        )
        pools[label] = {
            "pool": pool,
            "lists": e.pick(ranked, old, pool) if len(pool) >= 20 else {},
        }
    specs = {
        "study": e.STUDY,
        "aids": sources,
        "archived_sids": len(chem),
        "archive": CHEM,
        "pools": pools,
        "ranks": e.digest(ROOT / "repurpose/rankings.csv"),
        "plan": e.digest(BASE / "DECISIONS.md"),
        "materials": e.digest(BASE / "materials.csv"),
        "selected": e.digest(BASE / "selected.csv"),
    }
    e.public(BASE / "frozen.json", specs, check)
    for code in panel():
        n = len({r["key"] for r in detailed if r["ranked"] and r["assay"] == code})
        if n >= 20:
            raise ValueError("Review before opening another pool")
    print(e.STUDY, len(links), [len(p["pool"]) for p in pools.values()], len(detailed))
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--database", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.database:
        locked(a.database, a.folder, not a.write)
    else:
        collect(a.folder, [AID])
        run(a.folder, a.folder, [AID])
