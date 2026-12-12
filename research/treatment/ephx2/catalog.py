"""Use well-separated activity controls for a masked response comparison."""

import argparse
import hashlib
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.optimize import linear_sum_assignment

from collect import PARENTS, TARGET

HERE = Path(__file__).resolve().parent
FP = GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
UNC = rdMolStandardize.Uncharger()


def publish(name, df, write):
    path = HERE / (name + ".csv")
    body = df.to_csv(index=False, float_format="%.10g")
    if write:
        path.write_text(body)
    elif path.read_text() != body:
        raise ValueError("Different result for " + name)


@cache
def normalize(smiles):
    if not smiles:
        return None, None
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None, None
        m = UNC.uncharge(rdMolStandardize.FragmentParent(m))
        Chem.SanitizeMol(m)
        return Chem.MolToInchiKey(m)[:14], Chem.MolToSmiles(m)


def library(folder):
    rows = [
        a
        for p in sorted(folder.glob("activity_*.json"))
        for a in json.loads(p.read_bytes())["activities"]
    ]
    assert len(rows) == len({a["activity_id"] for a in rows}) == 3360
    data = []
    for r in rows:
        assert (
            r["target_chembl_id"] == TARGET
            and r["standard_type"] == "IC50"
            and r["standard_units"] == "nM"
            and r["assay_type"] == "B"
        )
        if (
            r["assay_variant_accession"]
            or r["data_validity_comment"]
            or r["potential_duplicate"]
            or r["standard_value"] is None
        ):
            continue
        key, smi = normalize(r["canonical_smiles"])
        if not key:
            continue
        nm = float(r["standard_value"])
        ge = r["standard_relation"] in ["=", ">", ">="] and nm >= 10000
        # Exclude cell or whole-tissue response measurements from the weak evidence.
        ok = (
            r["bao_label"] in ["single protein format", "assay format"]
            and "phosphatase" not in r["assay_description"].lower()
            and "mutant" not in r["assay_description"].lower()
        )
        data.append(
            {
                "key": key,
                "smiles": smi,
                "compound": r["molecule_chembl_id"],
                "paper": r["document_chembl_id"],
                "assay": r["assay_chembl_id"],
                "format": r["bao_label"],
                "relation": r["standard_relation"],
                "nm": nm,
                "ok": ok,
                "weak": ge,
            }
        )
    return pd.DataFrame(data), hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def panel(folder):
    anchors = []
    for name in PARENTS:
        (p,) = json.loads((folder / (name + ".json")).read_bytes())["PropertyTable"][
            "Properties"
        ]
        key, smi = normalize(p["SMILES"])
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(smi)) == p["InChIKey"]
        anchors.append(
            {"name": name, "key": key, "smiles": smi, "id": "CID" + str(p["CID"])}
        )
    table = pd.DataFrame(anchors)
    refs, sha = library(folder)
    weak = refs.groupby("key").weak.all()
    pool = refs.loc[
        refs.key.isin(weak[weak].index) & refs.ok & ~refs.key.isin(table.key)
    ]
    pool = (
        pool.sort_values(["key", "smiles", "compound"])
        .drop_duplicates("key")
        .reset_index(drop=True)
    )
    fps = [FP.GetFingerprint(Chem.MolFromSmiles(m)) for m in pool.smiles]
    a = [FP.GetFingerprint(Chem.MolFromSmiles(m)) for m in table.smiles]
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in a])
    anchor, choice = linear_sum_assignment(-sim)
    assert np.array_equal(anchor, np.arange(len(a)))
    selected = pool.iloc[choice]
    rows = []
    for i, (_, r) in enumerate(selected.iterrows()):
        leave = max(
            DataStructs.TanimotoSimilarity(a[i], x) for j, x in enumerate(a) if i != j
        )
        other = max(sim[j, choice[i]] for j in range(len(a)) if i != j)
        details = {"pair": i + 1, "similarity": sim[i, choice[i]], "um": "0.1"}
        rows.append({**anchors[i], **details, "role": "reference", "chemistry": leave})
        rows.append(
            {
                "name": r.compound,
                "key": r.key,
                "smiles": r.smiles,
                "id": r.compound,
                **details,
                "role": "weak",
                "chemistry": other,
            }
        )
    out = pd.DataFrame(rows)
    assert out.key.is_unique
    # A fixed interleaving keeps each class away from a single block of prompt positions.
    out = out.iloc[[2, 5, 7, 0, 1, 6, 4, 3]].reset_index(drop=True)
    observed = refs.merge(
        out[["name", "key"]], on="key", how="inner", validate="m:1"
    ).drop(columns="smiles")
    return (
        out,
        observed,
        pd.DataFrame(
            [
                {
                    "sha256": sha,
                    "activity_records": 3360,
                    "usable": len(refs),
                    "weak_pool": len(pool),
                }
            ]
        ),
    )


def tau(arms):
    root = HERE.parents[2] / "paper_watch" / "drug_screen"
    sys.path.insert(0, str(root))
    from predict import predict
    from train import margin

    old = pd.read_csv(root / "results/held_out_predictions.csv")
    previous = {normalize(s)[0] for s in old.parent}
    scored = predict(root / "results/network.npz", arms.smiles)
    return arms[["name", "key"]].assign(
        training_match=arms.key.isin(previous),
        estimated_tau=scored[:, 2],
        estimated_atp=scored[:, 3],
        tau_margin=margin(scored),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    trial, controls, source = panel(args.folder / "epids")
    print(
        trial[["name", "key", "role", "pair", "similarity"]].to_string(index=False),
        flush=True,
    )
    publish("panel", trial, args.write)
    publish("binding", controls, args.write)
    publish("chembl", source, args.write)
    publish("tau", tau(trial), args.write)
