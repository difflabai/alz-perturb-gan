"""Freeze the gene features, group splits and model inputs without outcome labels."""

import argparse
import json
import sys

import numpy as np
import pandas as pd

from roster import HERE, ROOT, D, chemistry, emit, read, setup, stamp
from vectors import features

sys.path.insert(0, str(ROOT / "drug_readouts"))
from predict import MAIN, project, tissue

SEED = 17122026
RULES = [
    "Training mean",
    "Three neighbors",
    "Chemistry",
    "CellGemma prefix",
    "CellGemma measured",
    "CellGemma generated",
]
PRIME = "Combined with ParticleGAN"
OBS = "Combined with measured cells"
CG = "CellGemma generated"
COMPS = ["Three neighbors", "Chemistry", OBS]
RNA = ["RNA", "Chemistry + RNA"]
POOLS = ["near", "all", "tight", "exact"]


def study():
    v = read(HERE / "compounds.csv", dtype={"code": str})
    chem, group = chemistry(v)
    np.testing.assert_array_equal(group, v.family)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(np.unique(group))
    return v, chem, order


def make_axes():
    axis = tissue()
    names = list(dict.fromkeys([MAIN, "Disease reversal", "ParticleGAN reversal"]))
    df = read(HERE / "vectors.csv.gz").set_index(["key", "pool"])
    m = read(HERE / "amounts.csv").set_index(["key", "pool"])
    if df.shape[1] != 978 or not df.index.equals(m.index) or not m.index.is_unique:
        raise ValueError("RNA join")
    if (m.loc[(slice(None), "near"), "factor"] > 2 + 1e-8).any():
        raise ValueError("Distant lines")
    out, genes = project(df, axis[names])
    out["Coverage"] = m.lines
    if D == "osteo":
        for k in m:
            if k.startswith(("formation_", "breakdown_")):
                out[k] = m[k]
        # Check the overlapping broad profiles against their earlier derivation.
        saved = read("lincs/vectors.csv.gz").query("pool=='full'").set_index("key")
        current = df.xs("all", level="pool")
        old = saved.loc[current.index, current.columns]
        np.testing.assert_allclose(current, old, rtol=0, atol=1e-10)
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Unusable features")
    if not np.allclose(np.linalg.norm(df.values, axis=1), 1):
        raise ValueError("Mis-scaled RNA")
    return out.reset_index(), genes


def identities(v):
    m = read("cell_checks/mapping.csv")
    m = m[
        m.panel.isin(
            {
                "copd": ["Prestwick"],
                "osteo": ["Signaling", "Epigenetic"],
                "alz": ["Tau"],
            }[D]
        )
    ].copy()
    if D == "copd":
        m["inchikey"] = m.recorded
    m = m[m.inchikey.isin(v.key)]
    if m.groupby("inchikey").status.nunique().max() > 1 or set(m.inchikey) != set(
        v.key
    ):
        raise ValueError("Identity mapping")
    a = v[["key", "name", "external_id", "listed", "test"]].copy()
    a["status"] = a.key.map(m.set_index("inchikey").status.groupby(level=0).first())
    a["strict"] = a.status.isin(["matched", "no exact match"])
    a["usable_listing"] = a.listed & a.status.eq("matched")
    if not (a.loc[a.listed & a.strict, "status"] == "matched").all():
        raise ValueError("Unconfirmed product ID")
    return a


def freeze(check=False):
    setup(True)
    v, _, order = study()
    a = identities(v)
    emit("identity.csv", a, check)
    scores, genes = make_axes()
    gen = features()
    if not all(
        x.shape == (len(v), 2560)
        and np.isfinite(x).all()
        and (np.linalg.norm(x, axis=1) > 0).all()
        for x in gen.values()
    ):
        raise ValueError("Model rows")
    emit("signals.csv", scores, check)
    emit(
        "groups.csv",
        pd.DataFrame({"family": order, "position": np.arange(len(order))}),
        check,
    )
    files = [
        "identity.csv",
        "compounds.csv",
        "vectors.csv.gz",
        "selected.csv.gz",
        "coverage.csv",
        "sources.csv.gz",
        "links.csv",
        "amounts.csv",
        "signals.csv",
        "prompts.csv.gz",
        "inference.json",
        "groups.csv",
    ]
    if (HERE / "embeddings.npz").exists():
        files.append("embeddings.npz")
    if D == "osteo":
        files.append("markers.csv")
    files.extend(["../repurpose/contrasts.csv.gz", "../tissue_check/changes.csv.gz"])
    if D == "copd":
        files.append("../tissue_check/trial_effects.csv.gz")
    emit(
        "inputs.json",
        {
            "study": D,
            "genes": genes,
            "main": MAIN,
            "primary": PRIME,
            "seed": SEED,
            "hashes": {f: stamp(HERE / f) for f in files},
        },
        check,
    )
    print(D, genes, len(v), len(scores))


def check_sources():
    x = json.loads((HERE / "inputs.json").read_text())
    for path, expected in x["hashes"].items():
        if stamp(HERE / path) != expected:
            raise ValueError("Changed " + path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    freeze(**vars(p.parse_args()))
