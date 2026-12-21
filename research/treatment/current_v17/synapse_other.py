"""Link the 102 structures to existing measurements, without changing the rankings."""

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem

from iteration_scope import local_imports, require_local

with local_imports():
    import synapse_panel as prep
    from synapse_panel import HERE, ROOT, D, P, publish, stamp
require_local(prep)
TABLES = {
    "tau": D / "results/held_out_predictions.csv",
    "repeats": D / "results/confirmation_subset.csv",
    "amyloid": D / "amyloid/parent_results.csv",
    "neurites": D / "results/neurite_overlap.csv",
    "tolerance": D / "neuronal_tolerance/market_matches.csv",
    "first": HERE / "first/panel.csv",
    "three": HERE / "three/observations.csv.gz",
}
FILES = [P / n for n in ["other_tests.csv", "neurites.csv", "tolerance.csv"]]
STAMP = P / "other_tests.json"


def join(panel, rows, how="left", validate="1:1"):
    tab = rows[rows.parent.isin(panel.parent)].copy()
    expected = panel.set_index("parent", verify_integrity=True).inchikey
    for s in tab.parent.unique():
        if Chem.MolToInchiKey(Chem.MolFromSmiles(s)) != expected[s]:
            raise ValueError("Mismatched parent")
    return panel.merge(
        tab, on="parent", validate=validate, how=how, suffixes=("", "_other")
    )


def check_tau(t):
    ids = t.worst_tau.notna()
    v = t.loc[ids]
    np.testing.assert_allclose(
        v.worst_tau, v[["tau1", "tau2"]].max(axis=1), atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(
        v.worst_viability,
        v[["viability1", "viability2"]].min(axis=1),
        atol=1e-7,
        rtol=1e-7,
    )
    if (
        not ids.equals(t.tau1.notna())
        or not ((v.worst_tau < -2) & (v.worst_viability >= -1)).eq(v.tau_pass).all()
    ):
        raise ValueError("Wrong tau outcome")
    a = t.loc[t.confirmation_repeat_positive.notna()]
    if (
        not (
            (a[["confirm_tau1", "confirm_tau2"]].max(axis=1) < -2)
            & (a[["confirm_viability1", "confirm_viability2"]].min(axis=1) >= -1)
        )
        .eq(a.confirmation_repeat_positive)
        .all()
    ):
        raise ValueError("Wrong repeat outcome")


def check_amyloid(t):
    a = t.loc[t.primary_pass.notna()]
    if (
        not ((a.ab42 <= 0.8) & (a.ratio <= 1) & (a.survival >= 0.9))
        .eq(a.primary_pass)
        .all()
    ):
        raise ValueError("Wrong amyloid outcome")


def combined(panel, tables):
    if len(panel) != 102 or not panel.inchikey.is_unique:
        raise ValueError("Panel changed")
    p = panel[["key", "name", "parent", "inchikey"]]
    tau = tables["tau"][
        ["parent", "cas", "name", "hit", "worst_tau", "worst_viability"]
    ].rename(columns={"hit": "tau_pass", "name": "tau_label"})
    out = join(p, tau)
    out = join(
        out,
        tables["repeats"][
            [
                "parent",
                "confirm_tau1",
                "confirm_tau2",
                "confirm_viability1",
                "confirm_viability2",
                "confirmation_repeat_positive",
            ]
        ],
    )
    amy = tables["amyloid"][
        [
            "parent",
            "screen_name",
            "primary_pass",
            "ab42",
            "ratio",
            "survival",
            "retest_count",
            "retest_ab42",
            "retest_ratio",
            "retest_status",
            "repeated",
        ]
    ]
    out = join(out, amy)
    for label, cols in [
        ("first", ["tau1", "tau2", "viability1", "viability2"]),
        (
            "three",
            [
                "donor1",
                "donor2a",
                "maximum",
                "minimum",
                "n",
                "air_flag",
                "bone_flag",
                "neuron_flag",
                "repurchase",
                "area",
            ],
        ),
    ]:
        item = tables[label].set_index("key", verify_integrity=True)
        out = out.join(item[cols], on="inchikey", validate="1:1")
    check_tau(out)
    check_amyloid(out)
    if len(out) != len(p) or (
        out.tau_pass.notna().sum(),
        out.primary_pass.notna().sum(),
        out.confirmation_repeat_positive.notna().sum(),
        out.air_flag.notna().sum(),
    ) != (35, 32, 5, 21):
        raise ValueError("Unexpected measurement coverage")
    nerve = join(
        p,
        tables["neurites"][["parent", "external_name", "effect", "nominal_uM"]],
        "inner",
        "1:m",
    )
    tol = join(
        p, tables["tolerance"].loc[:, :"subthreshold_positive_cell"], "inner", "1:m"
    )
    for name, t in [("neurites", nerve), ("tolerance", tol)]:
        out[name + "_record"] = out.key.isin(t.key)
    return [out, nerve, tol]


def metadata():
    return {
        str(p.relative_to(ROOT)): stamp(p)
        for p in [HERE / "synapse_other.py", P / "panel.json", *TABLES.values(), *FILES]
    }


def run(check):
    _, panel = prep.frozen()
    a, b, c = combined(
        panel,
        {
            k: pd.read_csv(path, float_precision="round_trip")
            for k, path in TABLES.items()
        },
    )
    for dest, v in zip(FILES, [a, b, c], strict=True):
        publish(dest, v, check)
    publish(STAMP, metadata(), check)
    print(
        "Results available for",
        len(a),
        "structures",
        a.tau_pass.notna().sum(),
        a.primary_pass.notna().sum(),
        b.key.nunique(),
        c.key.nunique(),
    )
    print(
        a.loc[
            a.tau_pass.eq(True),
            [
                "name",
                "worst_tau",
                "worst_viability",
                "primary_pass",
                "ab42",
                "ratio",
                "survival",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
