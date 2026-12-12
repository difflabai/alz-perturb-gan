"""Reconcile the compound identifiers and derive per-plate drug effects."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from rdkit import Chem, rdBase

HERE = Path(__file__).resolve().parent
ASSAY = HERE.parents[2] / "paper_watch" / "drug_screen"
sys.path.insert(0, str(ASSAY))
from structures import parent_structure

BOOKS = {
    "mmc2.xlsx": "9555c843a869aa3495b379909ee0100824f48a94491df3746a414523e3a39029",
    "mmc3.xlsx": "51a2933e5e1347669fdd23a24fff6d87824cd2478a78a70d2a68094abd5281ff",
}
NAMES = [
    "rescue",
    "neuron_rest",
    "astro_rest",
    "micro_rest",
    "astro_challenge",
    "micro_challenge",
]
MINIMUM = np.array([0.30, 0.90, 0.80, 0.80, 0.80, 0.80])
EXTRA = ["interaction", "injury"]
POS = "BAY61"
VEHICLE = "DMSO"


def sheet(folder, name):
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != BOOKS[name]:
        raise ValueError(f"{name} has changed")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        yield from book.active.values
    finally:
        book.close()


def compound_table(folder):
    rows = sheet(folder, "mmc2.xlsx")
    assert next(rows)[:3] == ("ID", "Name", "CHEMBL_ID")
    drugs = []
    for number, name, code, *mechanisms in rows:
        targets = sorted(
            {re.sub(r"[*#~]+$", "", str(x).strip()).upper() for x in mechanisms if x}
        )
        drugs.append(
            {
                "code": code,
                "number": number,
                "drug": name.strip(),
                "targets": "|".join(targets),
            }
        )
    result = pd.DataFrame(drugs).set_index("code").sort_index()
    assert len(result) == 227 and result.index.is_unique and result.number.is_unique
    return result


def connectivity(parent):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(parent))[:14] if parent else ""


def resolve(folder, drugs):
    # Files from the ChEMBL molecule endpoint, 30 sorted identifiers per batch.
    rows = []
    for i in range(0, len(drugs), 30):
        file = folder / "birkle" / f"ch{i}.json"
        records = json.loads(file.read_text())["molecules"]
        assert {r["molecule_chembl_id"] for r in records} <= set(
            drugs.index[i : i + 30]
        )
        for row in records:
            structure = row["molecule_structures"]
            rows.append(
                {
                    "code": row["molecule_chembl_id"],
                    "pref_name": row["pref_name"] or "",
                    "smiles": structure["canonical_smiles"],
                    "source_key": structure["standard_inchi_key"],
                    "phase": row["max_phase"] if row["max_phase"] is not None else "",
                }
            )
    table = pd.DataFrame(rows).set_index("code").reindex(drugs.index).fillna("")
    table.to_csv(HERE / "chembl.csv")


def registry(folder):
    drugs = compound_table(folder)
    tab = pd.read_csv(
        HERE / "chembl.csv", keep_default_na=False, index_col="code", dtype=str
    )
    assert tab.index.equals(drugs.index)
    products = pd.read_csv(ASSAY / "market/ingredients.csv", keep_default_na=False)
    parents = pd.read_csv(ASSAY / "results/held_out_predictions.csv")
    assert parents.parent.is_unique
    active = {}
    with rdBase.BlockLogs():
        seen = set(parents.parent.map(connectivity))
        for row in products.itertuples():
            if not row.smiles:
                continue
            parent = parent_structure(row.smiles)
            if parent:
                active.setdefault(parent, []).append(row.name)
    result = drugs.join(tab)
    for row in result.itertuples():
        status = "ok"
        s = row.smiles
        parent = ""
        if not s:
            status = "missing ChEMBL"
        else:
            with rdBase.BlockLogs():
                m = Chem.MolFromSmiles(s)
                if m is None or Chem.MolToInchiKey(m) != row.source_key:
                    status = "key conflict"
                else:
                    parent = parent_structure(s)
                    if not parent:
                        status = "ambiguous parent"
        key = connectivity(parent)
        if parent and key in seen and parent not in set(parents.parent):
            status = "connectivity-only overlap"
        result.loc[row.Index, "parent"] = parent
        result.loc[row.Index, "key"] = key
        result.loc[row.Index, "status"] = status
        result.loc[row.Index, "oral_match"] = "|".join(sorted(active.get(parent, [])))
        result.loc[row.Index, "tau_set"] = (
            "held family"
            if parent in set(parents.parent)
            else ("new" if status == "ok" else "excluded")
        )
    result["known"] = result.number.eq(31) | result.drug.str.lower().isin(
        ["neflamapimod", "losmapimod"]
    )
    assert result.known.sum() == 3
    return result


def wells(folder, repeats, drugs):
    rows = sheet(folder, "mmc3.xlsx")
    headers = next(rows)
    assert [headers[i].split()[0] for i in (12, 15, 17)] == [
        "Astrocyte",
        "Neuron",
        "Microglia",
    ]
    data = []
    for row in rows:
        # Numerical observations from other repeats never enter this table.
        if row[4] not in repeats or row[0] == "NA":
            continue
        number, code, condition, tech, repeat, plate = row[:6]
        if number in (POS, VEHICLE):
            code = number
        else:
            assert drugs.at[code, "number"] == number
        data.append(
            (repeat, plate, condition, code, tech, row[7], row[15], row[12], row[17])
        )
    df = pd.DataFrame(
        data,
        columns=[
            "repeat",
            "plate",
            "condition",
            "code",
            "tech",
            "well",
            "neuron",
            "astro",
            "micro",
        ],
    )
    assert (
        set(df.repeat) == set(repeats) and not df.duplicated(["repeat", "well"]).any()
    )
    assert (
        set(df.condition) == {"+", "-"}
        and df[["neuron", "astro", "micro"]].ge(0).all().all()
    )
    return df


def ratios(h, c, base, challenge):
    gap = base.neuron - challenge.neuron
    assert gap > 0 and min(base) > 0
    r = (c.neuron - challenge.neuron) / gap
    return {
        "rescue": r,
        "neuron_rest": h.neuron / base.neuron,
        "astro_rest": h.astro / base.astro,
        "micro_rest": h.micro / base.micro,
        "astro_challenge": c.astro / base.astro,
        "micro_challenge": c.micro / base.micro,
        "interaction": r - (h.neuron - base.neuron) / gap,
        "injury": gap / base.neuron,
    }


def plate_effects(raw):
    records = []
    missing = []
    for (repeat, plate), group in raw.groupby(["repeat", "plate"]):
        avg = group.groupby(["code", "condition"])[["neuron", "astro", "micro"]].mean()
        base, challenge = avg.loc[(VEHICLE, "-")], avg.loc[(VEHICLE, "+")]
        codes = sorted(group.code.unique())
        for code in codes:
            if code == VEHICLE:
                continue
            fields = {"repeat": repeat, "plate": plate, "code": code}
            if (code, "-") not in avg.index or (code, "+") not in avg.index:
                missing.append(fields)
                continue
            td = group[group.code == code].tech.unique()
            tech = td.item() if len(td) == 1 and code != POS else 0
            records.append(
                {
                    **fields,
                    "tech": tech,
                    **ratios(
                        avg.loc[(code, "-")], avg.loc[(code, "+")], base, challenge
                    ),
                }
            )
    return pd.DataFrame(records), pd.DataFrame(missing)


def outcome(level):
    v = level.groupby(["repeat", "code"])[NAMES + EXTRA].mean()
    v["plates"] = level.groupby(["repeat", "code"]).size()
    v["margin"] = (v[NAMES] - MINIMUM).min(axis=1)
    v["passes"] = v.margin.ge(0)
    return v


def verify(name, frame, write=False):
    text = frame.to_csv(index=False, lineterminator="\n", float_format="%.10g")
    path = HERE / name
    if write:
        path.write_text(text)
    elif path.read_text() != text:
        raise ValueError("Output changed in " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        resolve(args.folder, compound_table(args.folder))
    reg = registry(args.folder)
    print(
        reg.status.value_counts(),
        len(reg[reg.oral_match.ne("")]),
        "oral matches",
        reg.tau_set.value_counts(),
    )
    print(
        "duplicate key", reg[reg.key.ne("") & reg.key.duplicated(False)].drug.tolist()
    )
    tab, miss = plate_effects(wells(args.folder, [1], reg))
    o = outcome(tab).xs(1)
    print(
        o.plates.value_counts(),
        "missing",
        len(miss),
        "tech",
        tab.tech.value_counts().to_dict(),
    )
    print(o.loc[POS].to_dict())
    print(o[NAMES].median(), o.passes.sum())
