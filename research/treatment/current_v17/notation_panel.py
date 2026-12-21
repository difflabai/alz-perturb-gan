"""Prepare two equivalent structure descriptions per parent without reading outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import rdkit
from rdkit import Chem
from transformers import AutoTokenizer

from iteration_scope import local_imports, require_local

with local_imports():
    import active_receipts
    import active_release as active
    import second_gene as f
    from second_gene import HERE, D, bf, cd, mi, publish, read, stamp
require_local(f, bf, mi, cd, active_receipts, active)
P = HERE / "notation"
PROTOCOL = HERE / "NOTATION_PLAN.md"
INPUT = P / "inputs.json"
VERSIONS = ("original", "A", "B")


def identity(s):
    m = Chem.MolFromSmiles(s)
    if m is None or not m.GetNumAtoms():
        raise ValueError("Invalid structure")
    return Chem.MolToSmiles(m, isomericSmiles=True), Chem.MolToInchiKey(m)


def key(parent, smiles):
    return hashlib.sha256((parent + "\n" + smiles).encode()).hexdigest()


def rewrite(parent, s, full, size):
    if rdkit.__version__ != "2025.09.6" or not full or identity(s) != (s, full):
        raise ValueError("Require the original canonical structure")
    mol = Chem.MolFromSmiles(s)
    q = {Chem.MolToSmiles(mol, rootedAtAtom=i) for i in range(mol.GetNumAtoms())}
    q.update(
        Chem.MolToRandomSmilesVect(mol, 256, randomSeed=20261221, isomericSmiles=True)
    )
    q.discard(s)
    if not q:
        raise ValueError("Could not rewrite parent")
    n = size(s)
    a = sorted(q, key=lambda t: (abs(size(t) - n), key(parent, t)))[:2]
    if len(a) == 1:
        a *= 2
    if any(identity(v) != (s, full) for v in a):
        raise ValueError("Rewriting changed stereochemistry or structure")
    return [s, *a]


def vocab(model):
    if model.name != bf.SNAPSHOT:
        raise ValueError("Wrong weights")
    return AutoTokenizer.from_pretrained(
        model, padding_side="left", local_files_only=True
    )


def panel(model):
    tok = vocab(model)
    old, _, _, _ = f.inputs()

    def size(s):
        return len(
            tok.encode(
                "Drug SMILES: " + s + "\nConcentration:", add_special_tokens=False
            )
        )

    rows = []
    for r in old.itertuples():
        vals = rewrite(r.key, r.smiles, r.inchikey, size)
        for k, s in zip(VERSIONS, vals, strict=True):
            rows.append(
                {
                    "parent": r.key,
                    "version": k,
                    "name": r.name,
                    "smiles": s,
                    "um": r.um,
                    "inchikey": r.inchikey,
                    "field_tokens": size(s),
                    "distinct": len(set(vals)),
                }
            )
    return pd.DataFrame(rows), tok


def verify(x):
    old, tissue, hashes, _ = f.inputs()
    if (
        len(x) != len(old) * 3
        or list(x.version) != list(VERSIONS) * len(old)
        or not x.um.eq(1).all()
    ):
        raise ValueError("Missing molecules or different exposure")
    for r in x.itertuples():
        t = old.iloc[r.Index // 3]
        if (
            (r.parent, r.name, r.inchikey, r.um) != (t.key, t["name"], t.inchikey, t.um)
            or identity(r.smiles) != (t.smiles, t.inchikey)
            or (t.smiles == r.smiles) != (r.version == "original")
        ):
            raise ValueError("Changed drug")
    if (
        not x.groupby("parent").smiles.transform("nunique").eq(x.distinct).all()
        or x.distinct.min() < 2
    ):
        raise ValueError("No alternative spelling")
    return tissue, hashes


def prompts(model, x, tok):
    _, hashes = verify(x)
    panel = x.drop_duplicates(["parent", "smiles"]).copy()
    panel["key"] = panel.parent + "_" + panel.version
    text = list(f.f.cf.prompts(panel, cd.OUT, model))
    if [r[1] for r in text] != ["blank", *panel.key] * 4 or len(
        {h for _, _, h, _ in text}
    ) != len(text):
        raise ValueError("Unequal or repeated templates")
    originals = {}
    receipts = []
    for state, k, h, t in text:
        if k == "blank":
            if hashes[state, k] != h:
                raise ValueError("Changed blank")
        else:
            parent, v = k.rsplit("_", 1)
            base = panel[panel.key == (parent + "_original")].iloc[0]
            new = panel[panel.key == k].iloc[0]
            if v == "original":
                if hashes[state, parent] != h:
                    raise ValueError("Changed canonical prompt")
                originals[state, parent] = t
            if (
                originals[state, parent].replace(
                    "Drug SMILES: " + base.smiles + "\n",
                    "Drug SMILES: " + new.smiles + "\n",
                )
                != t
            ):
                raise ValueError("More than the molecular representation changed")
        receipts.append(
            {
                "state": state,
                "key": k,
                "prompt_hash": h,
                "tokens": len(tok.encode(t, add_special_tokens=False)),
            }
        )
    lengths = pd.DataFrame(receipts)
    variants = lengths[lengths.key != "blank"].copy()
    variants["parent"] = variants.key.str.split("_").str[0]
    delta = variants.groupby(["state", "parent"]).tokens.transform("first")
    diff = variants.tokens - delta
    by_key = (
        panel.field_tokens - panel.groupby("parent").field_tokens.transform("first")
    ).to_numpy()
    if diff.tolist() != by_key.tolist() * 4:
        raise ValueError("Check context tokens")
    return [row for row in text if not row[1].endswith("_original")], lengths


def receipt():
    return {
        str(x.relative_to(HERE)): stamp(x)
        for x in (
            P / "panel.csv",
            P / "prompts.csv",
            f.P / "receipts.json",
            HERE / "notation_panel.py",
            PROTOCOL,
            HERE / "second_gene.py",
            HERE / "active_receipts.py",
        )
    }


def frozen():
    if json.loads(INPUT.read_bytes()) != receipt():
        raise ValueError("Changed chemical inputs")
    x = read(P / "panel.csv")
    verify(x)
    return x


def run(model, wheel, check):
    if model is None:
        if not check or wheel:
            raise ValueError("Pass the local model with its wheel")
        frozen()
        return
    active.audit(wheel)
    active_receipts.run(True, None)
    x, tok = panel(model)
    _, log = prompts(model, x, tok)
    publish(P / "panel.csv", x, check)
    publish(P / "prompts.csv", log, check)
    publish(INPUT, receipt(), check)
    frozen()
    print(
        D,
        len(x) // 3,
        "drugs,",
        x.drop_duplicates(["parent", "smiles"]).shape[0] - len(x) // 3,
        "new strings,",
        int((x.groupby("parent").field_tokens.nunique() == 1).sum()),
        "matched twice",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--wheel", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
