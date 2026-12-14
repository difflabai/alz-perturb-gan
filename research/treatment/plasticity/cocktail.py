"""Predict the neural cocktail from disjoint training families before opening GSE193191."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
CORE = Path(os.environ["LUNG"]) / "research/treatment/mechanisms"
sys.path[:0] = [str(CORE), str(Path(os.environ["BONE"]) / "research/treatment/biopsy")]

from enrol import component_labels, loaded, place, save
from estradiol import fitmeans
from forecast import FULL, SIZES, bits_kernel, chemical, curve, language, predict
from represent import (
    STATES,
    entries,
    environment,
    features,
    load_model,
    pack,
    tensor_digest,
    unpack,
    vectors,
)
from responses import average, raw

NEW = {
    "CHEMBL52606": ("forskolin", 47936, "OHCQJHSOBUTRHG-KGGHGJDLSA-N"),
    "PUBCHEM90111638": ("zatolmilast", 90111638, "LTSUMTMGJHPGFX-UHFFFAOYSA-N"),
}
KNOWN = {
    "CHEMBL63": "HJORMJIFDVBMOB-UHFFFAOYSA-N",
    "CHEMBL430893": "HJORMJIFDVBMOB-LBPRGKRZSA-N",
    "CHEMBL193240": "MNDBXUUTURYVHR-UHFFFAOYSA-N",
    "CHEMBL502": "ADEBPBSSDYVVLD-UHFFFAOYSA-N",
}


def extras(data):
    rows = []
    for key, (name, cid, inci) in NEW.items():
        f = data / "plasticity" / (name + ".json")
        if f.exists():
            b = f.read_bytes()
        else:
            with urlopen(
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
                + name
                + "/property/SMILES,InChIKey,MolecularWeight/JSON",
                timeout=45,
            ) as u:
                b = u.read()
        (r,) = json.loads(b)["PropertyTable"]["Properties"]
        if (
            r["CID"] != cid
            or r["InChIKey"] != inci
            or Chem.MolToInchiKey(Chem.MolFromSmiles(r["SMILES"])) != inci
        ):
            raise ValueError("Parent mismatch")
        if not f.exists():
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_bytes(b)
        rows.append(
            {
                "key": key,
                "name": name,
                "inchikey": inci,
                "smiles": r["SMILES"],
                "um": "10",
            }
        )
    more = pd.DataFrame(rows)
    data, meta = features(more)
    if meta.unknown.any() or meta.key.tolist() != list(NEW):
        raise ValueError("Encoding")
    more["parent"] = meta.tau_parent
    if (
        more.parent.map(lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))).to_list()
        != more.inchikey.to_list()
    ):
        raise ValueError("Changed chemistry")
    more["prior_tau"] = meta.tau_train
    return more, data, meta


def expand(t, more):
    if (
        set(t.key) & set(NEW)
        or dict(t.loc[t.key.isin(KNOWN)].set_index("key").inchikey) != KNOWN
        or t.loc[t.key.isin(KNOWN), "test"].any()
    ):
        raise ValueError("Unexpected panel")
    roots = pd.read_csv(CORE / "linkage.csv", keep_default_na=False)
    roots = roots.loc[roots.parent.ne("")].reset_index(drop=True)
    src = roots.set_index("key")
    if (
        not src.index.is_unique
        or src.at["CHEMBL52606", "inchikey"] != NEW["CHEMBL52606"][2]
        or src.inchikey.str[:14].eq(NEW["PUBCHEM90111638"][2][:14]).any()
    ):
        raise ValueError("Changed structures")
    assert src.family.loc[t.key].to_list() == t.family.to_list()
    joint = pd.concat([roots.parent, more.parent], ignore_index=True)
    groups = component_labels(joint)
    root_by_key = pd.Series(groups[: len(roots)], index=roots.key)
    common = set(root_by_key[list(KNOWN)]) | set(groups[len(roots) :])
    excluded = set(roots.loc[root_by_key.isin(common).to_numpy(), "family"])
    if set(roots.loc[roots.family.isin(excluded), "key"]) != set(
        root_by_key.index[root_by_key.isin(common)]
    ):
        raise ValueError("Partial family")
    added = more.copy()
    added["test"] = True
    added["family"] = [src.at["CHEMBL52606", "family"], "PUBCHEM90111638"]
    added["prior_rna"] = [src.at["CHEMBL52606", "prior_rna"], False]
    added["seen"] = added.prior_rna | added.prior_tau
    if set(added) != set(t):
        raise ValueError("Incompatible query")
    base = t.copy()
    base.loc[base.family.isin(excluded), "test"] = True
    whole = pd.concat([base, added], ignore_index=True)
    order = whole.key.argsort(kind="stable").to_numpy()
    a = whole.iloc[order].reset_index(drop=True)
    if not a.key.is_unique or not a.key.is_monotonic_increasing:
        raise ValueError("Order")
    return a, order, excluded


def join(train, special, order):
    if set(train) != set(special):
        raise ValueError("Representations")
    result = {}
    for label, x in train.items():
        ax = int(label == "assay")
        if x.shape[ax] != len(order) - len(NEW) or special[label].shape[ax] != len(NEW):
            raise ValueError("Dimension")
        result[label] = np.take(
            np.concatenate([x, special[label]], axis=ax), order, axis=ax
        )
    return result


def prompts(q, mode, device, write):
    rec = list(entries("alz", q))
    panel = pd.DataFrame([x for x, y in rec])
    saved = pd.read_csv(place("alz") / "prompts.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(
        panel.loc[panel.key.eq("blank")].reset_index(drop=True),
        saved.loc[saved.key.eq("blank")].reset_index(drop=True),
    )
    if len(rec) != 6 or set(panel.state) != set(STATES):
        raise ValueError("Prompt count")
    save(HERE / "prompts.csv", panel, write and mode == "prepare")
    if mode == "prepare":
        return {}
    dest = HERE / "plasticity.npz"
    if mode == "forward":
        model = load_model(device)
        save(
            HERE / "environment.csv", pd.DataFrame([environment(model, device)]), write
        )
        bits = np.stack([s for _, s in vectors(rec, model, device, "plasticity")])
        pack(dest, {"bits": bits, "hashes": panel["hash"].to_numpy(dtype=str)}, write)
    with np.load(dest, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["hashes"], panel["hash"].to_numpy())
        bits = z["bits"]
    states = unpack(bits).astype(float)
    if states.shape != (6, 2, 2560) or not np.isfinite(states).all():
        raise ValueError("Invalid state")
    if mode == "forward":
        return {}
    ext = {}
    with np.load(place("alz") / "states.npz", allow_pickle=False) as past:
        assert past["keys"][0] == "blank"
        for name in STATES:
            i, *j = panel.index[panel.state.eq(name)]
            assert panel.at[i, "key"] == "blank" and panel.loc[
                j, "key"
            ].to_list() == list(NEW)
            np.testing.assert_array_equal(bits[i, 1], past[name][0])
            ext[name] = states[j, 1] - states[i, 1]
            if name == "separate":
                np.testing.assert_array_equal(bits[i, 0], past["prefix"][0])
                ext["prefix"] = states[j, 0] - states[i, 0]
    return ext


def run(a):
    more, extra, meta = extras(a.data)
    mode = "prepare" if a.prepare else "forward" if a.forward else "replay"
    save(HERE / "chemistry.csv", meta, a.prepare and a.write)
    extra.update(prompts(more, mode, a.device, a.write))
    if a.forward:
        return
    base = loaded("alz")
    t, order, families = expand(base, more)
    query = np.flatnonzero(t.key.isin(set(NEW) | set(KNOWN)))
    if len(query) != 6 or not t.test.iloc[query].all():
        raise ValueError("Queries")
    save(HERE / "compounds.csv", t.iloc[query], a.prepare and a.write)
    inputs = chemical("alz", base)
    if not a.prepare:
        inputs.update(language("alz", base))
    x = join(inputs, extra, order)
    meta, all_rna = raw(False)
    src = meta["alz"]
    if src.test.any() or set(src.use) != {"target"}:
        raise ValueError("Test labels present")
    y = average(all_rna, src, t.key, "target")
    eligible = set(base.key[~base.test])
    if (
        not np.array_equal(np.isfinite(y).all(axis=1), t.key.isin(eligible).to_numpy())
        or not np.isnan(y[~t.key.isin(eligible)]).all()
    ):
        raise ValueError("Unexpected RNA")
    fp = bits_kernel(x["fingerprint"])
    rows = []
    nearest = []
    out = {"gene": all_rna.columns.to_numpy()}
    hashes = []
    for ratio in SIZES:
        idx = curve(t, ratio)
        if set(t.family.iloc[idx]) & families or t.test.iloc[idx].any():
            raise ValueError("Family overlap")
        pred = predict(x, t, idx, query, y[idx])
        rows.append(
            {
                "size": ratio,
                "training": len(idx),
                "families": t.iloc[idx].family.nunique(),
                "excluded_families": " ".join(sorted(families)),
                "extra_exclusions": int(
                    (~base.test & base.family.isin(families)).sum()
                ),
                "key_hash": tensor_digest(t.key.iloc[idx].to_numpy(dtype=str)),
                "train_hash": tensor_digest(y[idx]),
            }
        )
        print(ratio, len(idx), len(pred), flush=True)
        for q in query:
            neighbor = idx[np.argmax(fp[q, idx])]
            nearest.append(
                {
                    "size": ratio,
                    "key": t.at[q, "key"],
                    "neighbor": t.at[neighbor, "key"],
                    "structure": t.at[neighbor, "name"],
                    "tanimoto": fp[q, neighbor],
                }
            )

        if a.prepare:
            continue
        means = fitmeans(x, t, idx, y[idx])
        if set(pred) != set(FULL) or set(means) != set(FULL):
            raise ValueError("Incomplete methods")
        for name, z in pred.items():
            hashes.append(
                {
                    "size": ratio,
                    "method": name,
                    "prediction": tensor_digest(z),
                    "center": tensor_digest(means[name]),
                }
            )
            for q, vec in zip(query, z, strict=True):
                key = t.at[q, "key"]
                tag = f"{name}|{ratio:g}|{key}"
                out[tag + "|raw"] = vec
                out[tag + "|centered"] = vec - means[name]
        for q in query:
            key = t.at[q, "key"]
            if key in KNOWN:
                tag = f"Observed|{ratio:g}|{key}"
                out[tag + "|raw"] = y[q]
                out[tag + "|centered"] = y[q] - y[idx].mean(0)
    save(HERE / "training.csv", pd.DataFrame(rows), a.prepare and a.write)
    save(HERE / "nearest.csv", pd.DataFrame(nearest), a.prepare and a.write)
    if not a.prepare:
        save(HERE / "forecasts.csv.gz", pd.DataFrame(out), a.write)
        save(HERE / "hashes.csv", pd.DataFrame(hashes), a.write)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--device", default="cuda:0")
    f = p.add_mutually_exclusive_group()
    f.add_argument("--prepare", action="store_true")
    f.add_argument("--forward", action="store_true")
    p.add_argument("--write", action="store_true")
    run(p.parse_args())
