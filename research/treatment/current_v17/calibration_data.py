"""Read frozen signed CellGemma predictions and their paired assay measurements."""

from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_core as c
    from calibration_core import EXPECTED, HERE, STATES, D, merged_ids, read, unit
require_local(c)

with local_imports():
    import gene_match as src
require_local(src, src.g, src.first)
B = HERE / "predicted"
FILES = [
    B / "inputs.json",
    B / "compounds.csv",
    B / "inputs.csv",
    B / "first/run.json",
    B / "genes.csv.gz",
    HERE / "context/differences.csv.gz",
    HERE / "gene_match.py",
    HERE / "gene_first.py",
    HERE / "treated_levels.py",
]
SOURCES = [
    "vehicle",
    "vehicle_direct",
    "vehicle_projected",
    "vehicle_generated",
    "generated",
]


def panel():
    q = src.choices()
    expected = src.g.subset()
    pd.testing.assert_frame_equal(
        q.loc[q.um.eq(1), expected.columns], expected, check_exact=True
    )
    g = read(B / "genes.csv.gz")
    axis = read(HERE / "context/differences.csv.gz").set_index(
        "gene", verify_integrity=True
    )
    axis.index = axis.index.str.upper()
    if not axis.index.is_unique:
        raise ValueError("Ambiguous gene")
    values = src.first.frozen()
    meta = read(B / "inputs.csv")
    views = {}
    for k, v in zip(STATES, SOURCES, strict=True):
        h = meta[meta.state.eq(v)].reset_index(drop=True)
        idx = (
            h[h.key.eq("blank")]
            .reset_index()
            .set_index("plate", verify_integrity=True)["index"]
        )
        ref = idx.loc[q.plate if v.startswith("vehicle") else ["both"] * len(q)]
        if not h.um.iloc[ref].eq(0).all():
            raise ValueError("Blank has a dose")
        views[k] = src.select(h, v, values[v], q) - values[v][ref.to_numpy()].astype(
            float
        )
    ids = q.name + " (" + q.key + ")"
    z = pd.DataFrame(
        {
            "id": ids,
            "sample": ids + " " + q.um.astype(str),
            "name": q.name,
            "block": q.plate,
            "um": q.um,
            "key": q.key,
            "smiles": q.smiles,
            "earlier": q.family,
        }
    )
    return z, g.gene, -axis.loc[g.gene, "direct"].to_numpy(), views


def arguments(p):
    p.add_argument("counts", type=Path)
    p.add_argument("dictionary", type=Path)


def measure(t, genes, a):
    q = src.choices()
    if (
        not q.key.equals(t.key)
        or not q.um.equals(t.um)
        or not genes.equals(read(B / "genes.csv.gz").gene)
    ):
        raise ValueError("Changed neuron assignment")
    y, one, rest = src.assay(a.counts, a.dictionary)
    return y, [(one, rest)]


def load():
    t, genes, d, views = panel()
    if (
        (len(t), len(genes)) != EXPECTED[D]
        or not genes.is_unique
        or not t["sample"].is_unique
        or t.isna().any().any()
    ):
        raise ValueError("Changed assay or missing data")
    if (
        set(views) != set(STATES)
        or any(
            z.shape != EXPECTED[D] or not np.isfinite(z).all() for z in views.values()
        )
        or (t.um <= 0).any()
        or not np.isfinite(t.um).all()
        or len(d) != len(genes)
        or t.block.nunique() != 2
    ):
        raise ValueError("Changed features")
    t["family"] = merged_ids(t)
    if (
        t.groupby("key").family.nunique().max() != 1
        or not t.groupby("earlier").family.nunique().eq(1).all()
    ):
        raise ValueError("Split chemical family")
    rows = t.groupby("id")
    if (
        not rows.size().eq(2 if D == "alz" else 1).all()
        or not rows["block"].nunique().eq(1).all()
    ):
        raise ValueError("A choice spans plates")
    if D == "alz" and not all(set(a.um) == {1, 10} for _, a in rows):
        raise ValueError("Missing amount")
    return t, genes, unit(d, center=D != "copd"), views


if __name__ == "__main__":
    t, genes, d, v = load()
    print(
        D,
        len(genes),
        "genes",
        t.family.nunique(),
        "families",
        t.id.nunique(),
        "choices",
        len(t),
        "rows",
    )
    for name in sorted(t.block.unique()):
        tr, te = c.split(t, name, 1)
        print(name, len(te), len(tr), t.family.iloc[tr].nunique(), "training families")
