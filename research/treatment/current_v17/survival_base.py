"""Use only the drug identities and the three pre-existing cell screens."""

import argparse

import pandas as pd

from three_base import HERE, B, L, N, save, stamp, structural, table
from three_base import P as OLD

P = HERE / "survival"
FILES = {
    "plan": HERE / "SURVIVAL_PLAN.md",
    "script": HERE / "survival_base.py",
    "roster": HERE / "amyloid_cross/roster.csv",
    "old": OLD / "keys.csv",
    "tau": HERE / "first/panel.csv",
    "bone": B / "current_v17/osteoblasts/all_parents.csv",
    "neurons": N / "wider_tests/compounds.csv",
    "counts": HERE / "warnings/inputs/coverage.csv",
    "families": HERE / "three_base.py",
    "scaffold": L / "morphology/kernels.py",
}


def assays(x):
    if x[["tau1", "tau2", "viability1", "viability2"]].isna().any().any():
        raise ValueError("Missing neuron measurement")
    x = x.copy()
    x["bone"] = x.maximum.gt(30).where(x.maximum.notna())
    x["neuron"] = x[["viability1", "viability2"]].min(axis=1).lt(-1)
    x["both"] = (x.neuron & x.bone.eq(True)).where(x.maximum.notna())
    x["tau"] = x[["tau1", "tau2"]].max(axis=1).lt(-2)
    for col in ["low", "high"]:
        x[col + "_warning"] = x[col].lt(0.5).where(x[col].notna())
    return x


def population(x):
    if x.key.duplicated().any() or x.family.isna().any():
        raise ValueError("Incomplete family mapping")
    y = x.copy()
    y["added"] = ~x.earlier & x.maximum.notna()
    y["related"] = x.family.isin(x.family[x.earlier])
    y["independent"] = y.added & ~y.related
    y["strict_match"] = y.strict & y.unchanged_bone.eq(True)
    return y


def build():
    def get(k):
        raw = table(FILES[k])
        if raw.key.duplicated().any():
            raise ValueError(k)
        return raw

    a, n, b = get("roster"), get("neurons"), get("bone")
    families = structural(
        pd.concat(
            [
                z[["key", k]].rename(columns={k: "smiles"})
                for z, k in [
                    (n, "smiles"),
                    (b, "smiles"),
                    (a, "parent"),
                    (a, "matched"),
                ]
            ]
        )
    )
    x = a[["key", "name", "rows", "strict", "listed"]].copy()
    x["family"] = x.key.map(families)
    x["earlier"] = x.key.isin(get("old").key)
    for q in (
        get("tau")[["key", "tau1", "tau2", "viability1", "viability2"]],
        b[["key", "n", "maximum", "minimum", "unchanged"]].rename(
            columns={"unchanged": "unchanged_bone"}
        ),
        get("counts")[["key", "low", "high"]],
    ):
        x = x.merge(q, on="key", how="left", validate="1:1")
    x = assays(population(x))
    if (len(x), x.maximum.count(), x.earlier.sum(), x.added.sum()) != (
        1056,
        739,
        529,
        210,
    ):
        raise ValueError("Unexpected population")
    if (
        x.maximum.isna().ne(x.unchanged_bone.isna()).any()
        or (x.earlier & ~x.related).any()
    ):
        raise ValueError("Unmatched")
    return x


def manifest():
    return {
        **{k: stamp(f) for k, f in FILES.items()},
        "alerts": stamp(P / "alerts.csv"),
    }


def run(check):
    x = build()
    save(P / "alerts.csv", x, check)
    save(P / "lock.json", manifest(), check)
    print(len(x), x.independent.sum(), x[x.independent].family.nunique(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
