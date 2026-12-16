"""Select independent measurements by exact parent without examining response columns."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "shared_tests"))
import eligibility as e

STUDY = e.STUDY
AD = ROOT.parents[1] / "paper_watch/drug_screen"
PRIMARY = {"copd": ["Prestwick"], "osteo": ["Epigenetic"], "alz": ["Tau", "Amyloid"]}[
    STUDY
]
ROUND = ROOT.parent / "rounds"
DESCRIPTIONS = {
    "Prestwick": "Four-day airway growth signal above 1.96 in each of two donor columns at 5 µM",
    "Epigenetic": "Day 14 formation marker at least as high as control and both metabolic readings at least 80% of control",
    "Tau": "Lower tau ratio with retained ATP in both readings at 5 µM",
    "Amyloid": "Lower Aβ42 without a higher ratio and with retained cell count at 2 µM",
}


def maps():
    all_drugs = e.index(e.rows("extended/enrolled.csv"))
    current = e.index(e.rows("plasma_review/current.csv"))
    outside = e.index(
        e.rows(
            "wider_plates/drugs.csv.gz",
            [
                "key",
                "inchikey",
                "calibration",
                "levels",
                "on_hold",
                "main_peak",
                "alternative_peak",
            ],
        )
    )
    by_inchi = e.index(all_drugs.values(), ("inchikey",))
    if (set(outside) & set(current)) or (set(outside) | set(current)) != set(all_drugs):
        raise ValueError("original enrollment")
    for k, r in all_drugs.items():
        if k in current:
            if r["group"] not in ("original", "added"):
                raise ValueError(k)
            r["hold"] = current[k]["gap"] == "material"
        else:
            v = outside[k]
            if r["inchikey"] != v["inchikey"] or r["group"] not in ("history", "other"):
                raise ValueError("different parent")
            r["hold"] = int(v["levels"]) == 0 and int(v["on_hold"]) > 0
        if not r["inchikey"]:
            raise ValueError("missing")
    return all_drugs, current, outside, by_inchi


def sources():
    from rdkit import Chem, rdBase

    def card(panel, id, name, dose, smiles, record="", note=""):
        if "." in smiles and not note:
            note = "more than one fragment"
        if note:
            parent = ""
        else:
            if "." in smiles or not smiles:
                raise ValueError("parent")
            with rdBase.BlockLogs():
                parent = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))
            if not parent:
                raise ValueError("no InChIKey")
            if record and record != parent:
                if (panel, name) != ("Prestwick", "Cefotetan"):
                    raise ValueError((panel, name))
                note = "stereochemistry conflict"
        return {
            "panel": panel,
            "row": id,
            "source_name": name,
            "dose_uM": dose,
            "source_parent": smiles,
            "recorded": record,
            "inchikey": parent,
            "exclusion": note,
        }

    if STUDY == "copd":
        for r in e.rows("airway/reference.csv"):
            yield card(
                "Prestwick", r["entry"], r["entry"], 5, r["smiles"], r["inchikey"]
            )
        for r in e.rows("airway/registry.csv"):
            for d in (0.5, 5):
                yield card(
                    "ENZO",
                    r["entry"],
                    r["entry"],
                    d,
                    r["smiles"],
                    r["inchikey"],
                    "" if r["status"] == "eligible" else r["status"],
                )
    elif STUDY == "osteo":
        doses = e.index(e.rows(HERE / "doses.csv"), ("number",))
        for r in e.rows("morphology/parents.csv"):
            series = r["series"].title()
            num = r["number"]
            dose = 3 if series == "Signaling" else doses.pop(num, {}).get("uM", "")
            yield card(
                series, num, r["name"], dose, r["parent"], r["key"], r["excluded"]
            )
        if doses:
            raise ValueError("unknown named dose")
    else:
        for i, r in enumerate(
            e.rows(AD / "results/held_out_predictions.csv", ["name", "parent"]), 2
        ):
            yield card("Tau", str(i), r["name"], 5, r["parent"])
        flagged = {
            r["screen_name"]
            for r in e.rows(
                AD / "amyloid_model/revised_assay_identities.csv", ["screen_name"]
            )
        }
        for i, r in enumerate(
            e.rows(AD / "amyloid_model/held_out.csv", ["assay_names", "parent"]), 2
        ):
            changed = flagged.intersection(r["assay_names"].split(" | "))
            yield card(
                "Amyloid",
                str(i),
                r["assay_names"],
                2,
                r["parent"],
                note="revised mapping" if changed else "",
            )
        for r in e.rows("cell_state/drugs.csv"):
            if float(r["um"]) != 1:
                raise ValueError("different drug level")
            yield card("Glia", r["name"], r["name"], 1, r["smiles"], r["key"])


def pair_registry(check):
    _, _, _, by_inchi = maps()
    ids = list(sources())
    counts = Counter(
        (r["panel"], r["inchikey"], r["dose_uM"]) for r in ids if not r["exclusion"]
    )
    if len({(r["panel"], r["row"], r["dose_uM"]) for r in ids}) != len(ids):
        raise ValueError("duplicate source")
    for r in ids:
        p, k = r["panel"], r["inchikey"]
        if not r["exclusion"] and counts[p, k, r["dose_uM"]] > 1:
            if p == "Signaling":
                if str(r["row"]) not in {"22", "31"}:
                    raise ValueError("unexpected duplicate")
            else:
                r["exclusion"] = "ambiguous"
        t = by_inchi.get(k, {}) if not r["exclusion"] else {}
        status = r.pop("exclusion") or (
            "no exact match" if not t else "material hold" if t["hold"] else "matched"
        )
        r.update(
            status=status,
            key=t.get("key", ""),
            name=t.get("name", ""),
            group=t.get("group", ""),
            role=t.get("old_role", ""),
        )
    e.save(HERE / "mapping.csv", ids, check)
    return ids


def path(panel):
    return ROUND / ("2026-12-16-cells-" + panel.lower())


def selections(check, rows=None):
    rows = rows or e.rows(HERE / "mapping.csv")
    ranks, families, previous = e.inputs()
    d, _, _, by_inchi = maps()
    tests = defaultdict(set)
    for r in rows:
        if r["status"] != "matched":
            continue
        k = r["key"]
        if d[k]["hold"] or by_inchi[r["inchikey"]]["key"] != k:
            raise ValueError(k)
        if k in ranks:
            if (
                r["role"] != "listed"
                or r["group"] != "original"
                or families[k]["inchikey"] != r["inchikey"]
            ):
                raise ValueError("listed")
            tests[r["panel"]].add(k)
    saved = {}
    for panel in PRIMARY:
        pool = tests[panel]
        print(STUDY, panel, len(pool))
        picks = e.pick(ranks, previous, pool)
        if not picks:
            if path(panel).exists():
                raise ValueError("rankings without data")
            continue
        info = {
            "title": e.LABEL + " · " + panel + " cell measurement",
            "endpoint": DESCRIPTIONS[panel] + ".",
            "design": f"Retrospective. Ten choices per method among {len(pool)} compounds with archived gene predictions and a parent match. An earlier study used some of these compounds. This does not measure clinical benefit.",
            "source": "research/treatment/cell_checks/PLAN.md",
        }
        e.public(path(panel) / "round.json", info, check)
        e.public(path(panel) / "picks.json", picks, check)
        saved[panel] = picks
    return tests, saved


if __name__ == "__main__":
    check = e.checkarg()
    selections(check, pair_registry(check))
