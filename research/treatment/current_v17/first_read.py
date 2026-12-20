"""Prepare ordered response measurements and validate against paired study summaries."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers.integrations import hub_kernels as _hf_kernels  # noqa: F401

from warning_fit import s
from warning_sources import HERE, D, stamp

P = HERE / "first"
LAB = s.ROOT.parents[1] / "paper_watch" / "drug_screen"
PLAN = {
    "alz": "2a46f6e2102b840718d9def7ea3c8c76866a6756",
    "osteo": "9ec15e1db9c73d01ebb85a8e694cbe5689e72c14",
    "copd": "155c271973018787ba33f30aa32466840a97656d",
}[D]
DESIGN = {"alz": ["tau", "viability"], "copd": ["growth"], "osteo": ["activity"]}
N = s.SCREEN[D][0]


def save(name, content, check):
    s.save(P / name, content, check)


def from_neurons(x, table):
    from rdkit import Chem

    sys.path.insert(0, str(LAB))
    import structures as st

    t, record = st.load_panel(table, LAB / "pubchem.csv")
    chem = pd.Index(
        [Chem.MolToInchiKey(Chem.MolFromSmiles(k)) for k in t.index], name="key"
    )
    if not chem.is_unique or set(chem) != set(x.key):
        raise ValueError("Parent or formulation changed")
    t = t.set_index(chem).loc[x.key].reset_index(drop=True)
    for k in ["cas", "name", "source_rows"]:
        np.testing.assert_array_equal(t[k], x[k])
    np.testing.assert_allclose(
        t[["tau1", "tau2"]].max(1), x.worst_tau, atol=1e-7, rtol=1e-8
    )
    np.testing.assert_allclose(
        t[["viability1", "viability2"]].min(1), x.worst_viability, atol=1e-7, rtol=1e-8
    )
    return t[st.BATCHES].copy(), {
        "screen": st.S1_SHA256,
        "catalog": stamp(LAB / "pubchem.csv"),
        "pipeline": stamp(LAB / "structures.py"),
        "coverage": record,
    }


def views(u, reverse=False):
    def direction(k):
        if D == "alz":
            a, v = u[f"tau{k}"].to_numpy(float), u[f"viability{k}"].to_numpy(float)
            score = np.minimum(-2 - a, v + 1)
            flag = (a < -2) & (v >= -1)
            return (
                score,
                flag,
                np.stack([-a, v], 1),
                np.clip(np.stack([a, v, score], 1), -6, 6),
            )
        if D == "copd":
            score = u[f"growth{k}"].to_numpy(float)
            cut = 1.96
            flag = score > cut
            data = score.clip(-6, 6)
        else:
            score = -u[f"activity{k}"].to_numpy(float)
            cut = -0.7
            flag = score > cut
            data = score
        return (
            score,
            flag,
            np.stack([-abs(score - cut), flag.astype(float)], 1),
            data[:, None],
        )

    x, anchor, extra, details = direction(2 if reverse else 1)
    y, target, _, _ = direction(1 if reverse else 2)
    return x, anchor, extra, details, y, target


def metadata(source):
    paths = [
        s.WIDE / "outcomes.csv",
        s.OUT / "inputs.json",
        HERE / "FIRST_PLAN.md",
        HERE / "first_read.py",
        P / "panel.csv",
        HERE / "warning_sources.py",
        HERE / "warning_fit.py",
        HERE / "warning_model.py",
    ]
    return {"plan": PLAN, "inputs": {p.name: stamp(p) for p in paths}, "origin": source}


def prepare(table, check):
    t = s.frozen()
    x = (
        s.table(s.WIDE / "outcomes.csv")
        .set_index("key", verify_integrity=True)
        .loc[t.key]
        .reset_index()
    )
    np.testing.assert_array_equal(t.family, x.family)
    source = {}
    if D == "alz":
        if table is None:
            raise ValueError("Supply Table S1")
        data, source = from_neurons(x, table)
    elif D == "copd":
        data = x[["donor1", "donor2a"]].rename(
            columns={"donor1": "growth1", "donor2a": "growth2"}
        )
    else:
        data = x[["mts0", "mts14"]].rename(
            columns={"mts0": "activity1", "mts14": "activity2"}
        )
    if not np.isfinite(data.to_numpy()).all() or len(data) != N:
        raise ValueError("Missing assay result")
    full = pd.concat([t[["key", "name", "family", "fold", "order"]], data], axis=1)
    _, a, _, _, _, b = views(full)
    if D == "osteo":
        np.testing.assert_array_equal(a | b, x.flag)
    else:
        np.testing.assert_array_equal(a & b, x.slot)
    save("panel.csv", full, check)
    save("panel.json", metadata(source), check)
    locked()
    print(D, len(full), t.family.nunique(), len(t.fold.unique()), flush=True)


def locked():
    info = json.loads((P / "panel.json").read_text())
    if metadata(info["origin"]) != info:
        raise ValueError("Changed registry")
    t = s.frozen()
    p = s.table(P / "panel.csv")
    cols = ["key", "name", "family", "fold", "order"]
    pd.testing.assert_frame_equal(t[cols], p[cols], check_exact=True)
    if (
        not t.key.is_monotonic_increasing
        or not t.key.is_unique
        or not t.groupby("family").fold.nunique().eq(1).all()
    ):
        raise ValueError("Wrong order or broken family")
    return t, p


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--table", type=Path)
    a.add_argument("--check", action="store_true")
    prepare(**vars(a.parse_args()))
