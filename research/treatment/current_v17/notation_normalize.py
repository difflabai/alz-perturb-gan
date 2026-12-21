"""Normalize SMILES before CellGemma inference against a verified drug record.

Do not guess the parent, resolve a name, strip salts, change charge, fill missing
stereochemistry or change exposure. Supply a reference already verified separately.
"""

import argparse
from pathlib import Path

import pandas as pd
import rdkit
from rdkit import Chem

from iteration_scope import local_imports, require_local

with local_imports():
    import notation_panel as panel
    from notation_panel import HERE, P, f, publish, read, stamp
require_local(panel, f)
OUTPUT = P / "normalized.csv"


def canonical_input(candidate, *, verified_smiles, verified_key):
    """Return exactly the reference notation only after full identity checks."""
    if rdkit.__version__ != "2025.09.6":
        raise ValueError("Use the pinned RDKit")
    for s in [candidate, verified_smiles]:
        if (
            not isinstance(s, str)
            or not s
            or not s.isascii()
            or any(c.isspace() or c in ".|*" for c in s)
        ):
            raise ValueError("Expected one plain molecular structure")
    if not isinstance(verified_key, str) or len(verified_key) != 27:
        raise ValueError("Full InChIKey required")
    canonical, identifier = panel.identity(verified_smiles)
    if (canonical, identifier) != (verified_smiles, verified_key):
        raise ValueError("Require a verified canonical reference")
    obj = Chem.MolFromSmiles(candidate)
    if obj is None or any(a.GetAtomMapNum() for a in obj.GetAtoms()):
        raise ValueError("Unmapped molecule required")
    c, k = panel.identity(candidate)
    if c != canonical or k != verified_key:
        raise ValueError("Identity, charge or stereochemistry changed")
    return c


def normalized(x):
    source = x[x.version == "original"].set_index("parent", verify_integrity=True)
    out = x.copy()
    out.smiles = [
        canonical_input(
            r.smiles,
            verified_smiles=source.loc[r.parent].smiles,
            verified_key=source.loc[r.parent].inchikey,
        )
        for r in x.itertuples()
    ]
    for key, q in out.groupby("parent"):
        if (
            not q.name.eq(source.loc[key]["name"]).all()
            or not q.um.eq(source.loc[key].um).all()
            or not q.inchikey.eq(source.loc[key].inchikey).all()
        ):
            raise ValueError("Changed name, exposure or identity")
    return out


def run(model, check):
    x = panel.frozen()
    y = normalized(x)
    expected = read(P / "prompts.csv")
    reference = expected.set_index(["state", "key"], verify_integrity=True)
    if not model:
        if not check:
            raise ValueError("Supply model snapshot")
        q = read(OUTPUT)
    else:
        if model.name != panel.bf.SNAPSHOT:
            raise ValueError("Changed snapshot")
        values = y.copy()
        values["key"] = values.parent + "_" + values.version
        records = []
        for state, k, digest, _ in f.f.cf.prompts(values, panel.cd.OUT, model):
            if k == "blank":
                continue
            parent, v = k.rsplit("_", 1)
            original = reference.at[(state, parent + "_original"), "prompt_hash"]
            if original != digest:
                raise ValueError("Canonical prompt changed")
            records.append(
                {
                    "state": state,
                    "parent": parent,
                    "version": v,
                    "prompt_hash": digest,
                    "original": original,
                }
            )
        q = pd.DataFrame(records)
        publish(OUTPUT, q, check)
    if (
        len(q) != 4 * len(x)
        or q.duplicated(["state", "parent", "version"]).any()
        or set(q.state) != set(f.STATES)
    ):
        raise ValueError("Unexpected cases")
    for s, t in q.groupby("state"):
        if list(zip(t.parent, t.version, strict=True)) != list(
            zip(x.parent, x.version, strict=True)
        ):
            raise ValueError("Changed notation inventory")
        for r in t.itertuples():
            if (
                not r.prompt_hash
                == r.original
                == reference.at[(s, r.parent + "_original"), "prompt_hash"]
            ):
                raise ValueError("Wrong template")
    files = [HERE / "notation_normalize.py", panel.INPUT, OUTPUT]
    publish(
        P / "normalization.json",
        {str(z.relative_to(HERE)): stamp(z) for z in files},
        check,
    )
    print(len(q), "templates match the original inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
