"""Contrast total human levels, modeled partition and nominal cellular exposures."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cytokines import IDS, mass
from lock import HERE, save

KP = HERE.parents[1] / "brain_exposure"
PP = HERE.parents[1] / "plasma"


def sensitivity(folder):
    sys.path.insert(0, str(KP))
    try:
        from inputs import parent
        from predict import aggregate, fit
        from registry import registry
    finally:
        sys.path.pop(0)
    data, used = registry(folder)
    tr = aggregate(data[data.reason.eq("train")])
    cases = pd.read_csv(HERE.parent / "registry.csv").set_index("code")
    panel = cases.loc[list(IDS.values()), ["key", "parent"]].copy()
    panel["name"] = list(IDS)
    assert len(tr) == 111 and not set(panel.key) & (set(tr.key) | set(used.key))
    panel["parent"] = panel.parent.map(lambda x: parent(x)[1])
    assert panel.parent.map(lambda x: parent(x)[0]).equals(panel.key)
    pred = fit(tr, panel)
    err = pd.read_csv(KP / "by_drug.csv").ridge_error_log10.to_numpy()
    factor = 10 ** np.sort(err)[int(np.ceil(0.9 * len(err))) - 1]
    assert len(err) == 32 and (err >= 0).all()
    pred["lower"] = pred.ridge / factor
    pred["upper"] = pred.ridge * factor
    plasma = pd.read_csv(PP / "hypotheses.csv").set_index("key")
    assert plasma.loc[pred.key, "train_n"].eq(1383).all()
    pred["fraction"] = pred.key.map(plasma.ridge)
    pred["binding_tc"] = pred.key.map(plasma.max_tc)
    pred["factor"] = factor
    return pred.drop(columns="parent").reset_index()


def sources():
    # Part and day indices in Table 2 of the FSHD study. Each pair is a group summary.
    study = [
        ("A1", 8, 36.6, 195),
        ("B1", 6, 40.9, 201),
        ("B14", 6, 56.3, 395),
        ("A1", 8, 74.6, 367),
        ("B1", 6, 85.0, 410),
        ("B14", 6, 100.0, 632),
        ("C1", 5, 76.8, 403),
        ("C14", 5, 113.0, 650),
    ]
    x = []
    for pos, (label, n, peak, auc) in enumerate(study, 1):
        for kind, value in [("peak", peak), ("average12", auc / 12)]:
            x.append(
                {
                    "name": "losmapimod",
                    "column": pos,
                    "group": label,
                    "people": n,
                    "measure": kind,
                    "plasma_ng_ml": value,
                }
            )
    x.append(
        {
            "name": "neflamapimod",
            "column": 1,
            "group": "303",
            "people": 4,
            "measure": "CSF_quantifiable",
            "plasma_ng_ml": 14.96,
            "csf_ng_ml": 0.874,
            "paired_ratio": 0.062,
        }
    )
    df = pd.DataFrame(x)
    df["mass"] = df.name.map({n: mass(n) for n in IDS})
    for medium in ["plasma", "csf"]:
        df[medium + "_nM"] = 1000 * df[medium + "_ng_ml"] / df.mass
    return df


def scenarios(pk, ratios):
    merged = pk.merge(ratios, on="name", validate="many_to_one")
    assert len(pk) == len(merged) == 17
    x = merged[["name", "column", "group", "measure", "plasma_nM", "csf_nM"]].copy()
    x["modeled_free_plasma"] = merged.plasma_nM * merged.fraction
    for m in ["one", "median", "nearest", "ridge", "lower", "upper"]:
        x[m] = x.modeled_free_plasma * merged[m]
    x["CSF_over_ridge"] = x.csf_nM / x.ridge
    rows = []
    for dose, assay in [(1000, "rat_count"), (20000, "3D_figure")]:
        g = x[["name", "column", "group", "measure"]].copy()
        g["assay"] = assay
        g["nominal_nM"] = dose
        g["times_total_plasma"] = dose / x.plasma_nM
        g["times_total_csf"] = dose / x.csf_nM
        g["fraction_match_plasma_ridge"] = x.modeled_free_plasma / dose
        g["fraction_match_brain_ridge"] = x.ridge / dose
        rows.append(g)
    return x, pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    r = sensitivity(args.folder)
    s = sources()
    x, ratios = scenarios(s, r)
    for file, t in [("pk", s), ("model", r), ("partition", x), ("ratios", ratios)]:
        save(file + ".csv", t, args.write)
    print(r.round(4).to_string(index=False))
    print(x.tail(3).round(4).to_string(index=False))
