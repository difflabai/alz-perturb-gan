"""Freeze all same-budget choices. Use eligible cell counts and vehicle RNA only."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import blood_axes as ba
import blood_data as bd
import blood_first as cg
import blood_vehicle as bv
from v17 import HERE

B = ba.B
N = 10
TRAIN = bd.TRAIN[0]
REF = f"{TRAIN}_full_complete"
METHOD = "ParticleGAN"
MAIN = [
    "ParticleGAN",
    "direct",
    "projected",
    "complete",
    "vehicle",
    "tissue",
    "unsubtracted",
    "vehicle_unsubtracted",
    "alphabetical",
]
RULES = {
    "copd": "d7136036362e9cda9000a86f7a86ed2cbbc5730f",
    "alz": "4d5989612e73dc3ed10fba97fa5b214abd4fe2a3",
    "osteo": "979d89b55fd9def0316ea8093f12762d1ad70dff",
}


def log_cpm(x):
    total = x.sum(axis=1, keepdims=True)
    if (total <= 0).any() or x.min() < 0:
        raise ValueError("Missing counts")
    return np.log2(1 + x * (1e6 / total))


def controls(folder, axis):
    wells = bv.read("blood_wells.csv.gz")
    v = wells[wells.kind.eq(bv.VEHICLE)].reset_index(drop=True)
    if not v.groupby("plate").unit.nunique().eq(1).all():
        raise ValueError("Donor mix")
    rows = []
    with np.load(folder / "vehicle.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], v.id)
        np.testing.assert_array_equal(z["groups"], list(bv.GROUPS))
        genes = pd.Index(z["genes"]).str.upper()
        groups = z["values"]
    for panel, g in zip(bv.GROUPS, groups, strict=True):
        log = pd.DataFrame(log_cpm(g), columns=genes).loc[:, axis.index].to_numpy()
        for plate, idx in v.groupby("plate", sort=True).groups.items():
            rows_idx = list(itertools.permutations(idx, 2))
            a, b = np.asarray(rows_idx).T
            if not v.loc[np.unique(a), panel].ge(bv.MIN).all():
                raise ValueError("Vehicle count")
            noise = -ba.unit(log[a] - log[b]) @ ba.unit(axis.to_numpy())
            for (i, j), score in zip(rows_idx, noise, strict=True):
                rows.append(
                    {
                        "panel": panel,
                        "unit": v.unit[i],
                        "plate": plate,
                        "left": v.id[i],
                        "right": v.id[j],
                        "score": score,
                    }
                )
    frame = pd.DataFrame(rows)
    q = frame[frame.panel == "myeloid"]
    if len(q) != 336 or not np.isclose(q.score.mean(), 0):
        raise ValueError("Vehicle pairing")
    threshold = max(0.0, np.quantile(q.score, 0.95, method="linear"))
    return frame, threshold


def methods(n):
    raw = f"{n}_full_"
    key = f"{n}_"
    for method in ba.COMMON:
        yield (
            (METHOD if method == "generated" else method),
            key + method,
            raw + method,
            True,
        )
    yield "vehicle", "vehicle", raw + "complete", True
    yield "tissue", "tissue", "tissue_generated", True
    yield "unsubtracted", key + "generated", raw + "generated", False
    yield "vehicle_unsubtracted", "vehicle", raw + "complete", False
    yield "alphabetical", "", "", False
    for col in ba.COMMON:
        yield f"vehicle_{col}_axis", "vehicle", raw + col, True
        yield f"{col}_with_complete", key + col, raw + "complete", True
        yield f"{col}_with_model", key + col, raw + "generated", True
    yield "tissue_with_complete", "tissue", raw + "complete", True
    yield "tissue_with_model", "tissue", raw + "generated", True
    yield "vehicle_with_tissue", "vehicle", "tissue_generated", True
    yield "model_with_tissue", key + "generated", "tissue_generated", True


def opposition(v, axis):
    return -ba.unit(v) @ ba.unit(axis)


def ordering(compounds, s):
    t = compounds.loc[:, ["drug", "inchikey", "eligible", "roster", "in_range"]].copy()
    t["forecast"] = s if s is not None else np.nan
    t["alpha"] = t.drug.str.casefold()
    if s is None:
        t = t.sort_values(["alpha", "inchikey", "drug"])
    else:
        t = t.sort_values(
            ["forecast", "inchikey", "drug"], ascending=[False, True, True]
        )
    t["rank"] = t.eligible.cumsum().where(t.eligible).astype("Int64")
    t["picked"] = t["rank"].le(N).fillna(False)
    t = t.drop(columns=["alpha"])
    if t.picked.sum() != N or not t[t.picked].eligible.all():
        raise ValueError("Budget")
    return t


def plans(axes, compounds, values):
    rows = []
    for n in bd.TRAIN:
        for tag, state, key, subtract in methods(n):
            s = None
            if state:
                v = values[state]
                mat = v[:-1] - v[-1] if subtract else v[:-1]
                s = opposition(mat, axes[key].to_numpy())
            rows.append(
                ordering(compounds, s).assign(
                    train=n,
                    method=tag,
                    state=state,
                    direction=key,
                    blank_corrected=subtract,
                    primary_set=tag in MAIN,
                )
            )
    return pd.concat(rows, ignore_index=True)


def hashes():
    files = [
        "BLOOD_RULES.md",
        "blood_choose.py",
        "blood/forecast.json",
        "blood/tickets.csv.gz",
        "blood/picks.csv",
        "blood/vehicle_pairs.csv.gz",
    ]
    return {name: bd.cd.stamp(HERE / name) for name in files}


def frozen():
    ref = json.loads((B / "choices.json").read_text())
    if ref["sha256"] != hashes() or ref["rules"] != RULES[bd.STUDY]:
        raise ValueError("Drug list or settings changed")
    axes, compounds, values = cg.frozen()
    table = plans(axes, compounds, values)
    bd.publish("tickets.csv.gz", table, True)
    return axes, compounds, values, table, ref["cutoff"]


def run(folder, check):
    axes, compounds, values = cg.frozen()
    controls_frame, cutoff = controls(folder, axes[REF])
    bd.publish("vehicle_pairs.csv.gz", controls_frame, check)
    table = plans(axes, compounds, values)
    bd.publish("tickets.csv.gz", table, check)
    bd.publish(
        "picks.csv",
        table[table.picked & table.primary_set][
            [
                "train",
                "method",
                "rank",
                "drug",
                "inchikey",
                "forecast",
                "roster",
                "in_range",
            ]
        ],
        check,
    )
    bd.publish(
        "choices.json",
        {
            "sha256": hashes(),
            "rules": RULES[bd.STUDY],
            "cutoff": cutoff,
            "reference": REF,
            "budget": N,
        },
        check,
    )
    frozen()
    print(bd.STUDY, "fixed", len(table) // len(compounds), "orders", cutoff)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)
