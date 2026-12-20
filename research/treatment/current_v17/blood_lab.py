"""Compare each drug to its own library vehicle in all available people."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import blood_axes as ba
import blood_choose as ch
import blood_data as bd
import blood_vehicle as bv

MAIN = "myeloid"
B = bd.B
VARIANTS = {
    "myeloid": ("myeloid", 20),
    "myeloid50": ("myeloid", 50),
    "original": ("original", 20),
    "Tcell": ("Tcell", 20),
}
LOOKUP = {
    "myeloid": "myeloid",
    "myeloid50": "myeloid50",
    "original": "earlier labels",
    "Tcell": "T",
}


def profiles(folder, genes):
    w = bv.read("blood_wells.csv.gz")
    pairs = bv.read("paired_controls.csv.gz")
    with np.load(folder / "measured.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["ids"], w.id)
        np.testing.assert_array_equal(raw["groups"], list(bv.GROUPS))
        recorded = pd.Index(raw["genes"]).str.upper()
        ix = recorded.get_indexer(genes)
        if ix.min() < 0 or not recorded.is_unique:
            raise ValueError("Missing name")
        counts = raw["values"]
    with np.load(folder / "vehicle.npz", allow_pickle=False) as prev:
        np.testing.assert_array_equal(prev["ids"], w[w.kind == "vehicle"].id)
        np.testing.assert_array_equal(
            prev["values"], counts[:, w.kind.eq("vehicle").to_numpy()]
        )
    if counts.shape != (3, len(w), len(recorded)) or counts.min() < 0:
        raise ValueError("Bad aggregation")
    v = w[w.kind.eq("vehicle")].set_index("batch", drop=False, verify_integrity=True)
    ctrl = pd.Index(w.id).get_indexer(v.id.loc[w.batch])
    if (
        (ctrl < 0).any()
        or not np.array_equal(w.unit, w.unit.iloc[ctrl])
        or not np.array_equal(w.plate, w.plate.iloc[ctrl])
    ):
        raise ValueError("Wrong vehicle")
    for panel, (cell, limit) in VARIANTS.items():
        frame = w[
            ["id", "kind", "batch", "unit", "plate", "drug", "level", "total"]
        ].copy()
        frame["cells"] = w[cell].to_numpy()
        frame["vehicle"] = w.id.to_numpy()[ctrl]
        frame["control_cells"] = frame.cells.to_numpy()[ctrl]
        frame["control_total"] = frame.total.to_numpy()[ctrl]
        frame["eligible"] = frame.cells.ge(limit) & frame.control_cells.ge(limit)
        frame["panel"] = panel
        signed = (
            pairs[pairs.panel == LOOKUP[panel]]
            .set_index("id", verify_integrity=True)
            .loc[w.id]
        )
        for k in (
            "eligible",
            "control_cells",
            "vehicle",
            "cells",
            "unit",
            "plate",
            "batch",
            "kind",
            "control_total",
        ):
            np.testing.assert_array_equal(signed[k], frame[k])
        use = frame.eligible & frame.kind.ne("vehicle")
        j = np.flatnonzero(use)
        subset = frame[use].copy().reset_index(drop=True)
        group = counts[list(bv.GROUPS).index(cell)]
        if np.any((group.sum(1) > 0) != frame.cells.gt(0).to_numpy()):
            raise ValueError("Cell total mismatch")
        p = np.stack(
            [group[t.index].sum(0) for _, t in w[w.kind == "vehicle"].groupby("plate")]
        )
        plate = pd.Index(sorted(w.plate.unique())).get_indexer(subset.plate)
        if plate.min() < 0 or len(p) != 6:
            raise ValueError("Missing plate")
        obs = ch.log_cpm(group[j])[:, ix]
        paired = obs - ch.log_cpm(group[ctrl[j]])[:, ix]
        pooled = obs - ch.log_cpm(p)[plate][:, ix]
        subset["share"] = (subset.cells / subset.total) / (
            subset.control_cells / subset.control_total
        )
        subset["transcripts"] = group[j].sum(1)
        subset["control_transcripts"] = group[ctrl[j]].sum(1)
        yield panel, subset, paired, pooled


def comparisons(x):
    ids = x.unit.unique()
    if len(ids) != 3:
        raise ValueError("Wrong donor count")
    names = sorted(x.loc[x.kind.eq("poscon"), "drug"].unique())
    if names != ["Belinostat", "Dabrafenib"]:
        raise ValueError("Unexpected positive controls")
    return sorted(ids), names


def controls(panel, t, mat):
    def average(d, p):
        m = t.unit.eq(d) & t.kind.eq("poscon")
        if p is not None:
            m &= t.plate.eq(p)
        raw = []
        for name in names:
            use = m & t.drug.eq(name)
            if not use.any():
                raise ValueError("Missing plate control")
            raw.append(mat[use].mean(0))
        return ba.unit(np.stack(raw))

    ids, names = comparisons(t)
    records = []

    def judge(a, b, comparison, d1, d2):
        cos = a @ b.T
        for i, name in enumerate(names):
            records.append(
                {
                    "panel": panel,
                    "comparison": comparison,
                    "source": d1,
                    "target": d2,
                    "drug": name,
                    "same": cos[i, i],
                    "other": cos[i, 1 - i],
                    "recognized": cos[i, i] > cos[i, 1 - i],
                }
            )

    for d1 in ids:
        a, b = sorted(t[t.unit.eq(d1)].plate.unique())
        judge(average(d1, a), average(d1, b), "plates", a, b)
        judge(average(d1, b), average(d1, a), "plates", b, a)
        for d2 in ids:
            if d1 != d2:
                judge(average(d1, None), average(d2, None), "donors", d1, d2)
    return pd.DataFrame(records)


def steps(t, mat, pooled, axis, cutoff):
    result = t.copy()
    result["opposition"] = ch.opposition(mat, axis)
    result["plate_opposition"] = ch.opposition(pooled, axis)
    result["above"] = result.opposition.gt(cutoff)
    result["plate_ok"] = result.plate_opposition.gt(0)
    result["share_ok"] = result.share.ge(0.80)
    result["passes"] = result.above & result.plate_ok & result.share_ok
    return result


def summaries(results, compounds):
    all_rows = []
    for panel, t in results[results.kind.eq("test")].groupby("panel"):
        if t.duplicated(["unit", "drug"]).any():
            raise ValueError("Repeated test drug")
        drug = t.groupby("drug").agg(
            units=("unit", "nunique"),
            mean=("opposition", "mean"),
            minimum=("opposition", "min"),
            above=("above", "sum"),
            plate_minimum=("plate_opposition", "min"),
            plate_ok=("plate_ok", "sum"),
            share_minimum=("share", "min"),
            share_ok=("share_ok", "sum"),
            all_checks=("passes", "sum"),
        )
        cols = [
            "drug",
            "inchikey",
            "roster",
            "in_range",
            "free_peak_min_uM",
            "free_peak_max_uM",
        ]
        q = compounds[cols].join(drug, on="drug", validate="1:1").assign(panel=panel)
        for k in ["units", "above", "plate_ok", "share_ok", "all_checks"]:
            q[k] = q[k].fillna(0).astype(int)
        q["enough"] = q.units.eq(3)
        if panel == MAIN:
            np.testing.assert_array_equal(q.enough, compounds.eligible)
        q["repeats"] = q.above.eq(3)
        q["plate_repeats"] = q.repeats & q.plate_ok.eq(3)
        q["passes"] = q.all_checks.eq(3)
        np.testing.assert_array_equal(q.passes, q.plate_repeats & q.share_ok.eq(3))
        q["level_and_response"] = q.passes & q.in_range
        all_rows.append(q)
    return pd.concat(all_rows, ignore_index=True)


def leave_one(results):
    records = []
    for panel, t in results[results.kind.eq("test")].groupby("panel"):
        for criterion in ["above", "passes"]:
            p = (
                t.pivot(index="drug", columns="unit", values=criterion)
                .dropna()
                .astype(bool)
            )
            for who in p.columns:
                others = p.drop(columns=who).all(axis=1)
                records.append(
                    {
                        "panel": panel,
                        "held": who,
                        "rule": criterion,
                        "drugs": len(p),
                        "other_two": others.sum(),
                        "repeated": (others & p[who]).sum(),
                        "held_only": (~others & p[who]).sum(),
                        "held_total": p[who].sum(),
                    }
                )
    return pd.DataFrame(records)


def run(folder, check=False):
    axes, compounds, _values, _plans, cutoff = ch.frozen()
    ref, threshold = ch.controls(folder, axes[ch.REF])
    bd.publish("vehicle_pairs.csv.gz", ref, True)
    if cutoff != threshold:
        raise ValueError("Changed threshold")
    observations = []
    controls_table = []
    for panel, t, x, y in profiles(folder, axes.index):
        observations.append(steps(t, x, y, axes[ch.REF].to_numpy(), cutoff))
        controls_table.append(controls(panel, t, x))
    tests = pd.concat(observations, ignore_index=True)
    trials = summaries(tests, compounds)
    bd.publish("measured.csv.gz", tests, check)
    bd.publish("assay.csv", trials, check)
    bd.publish("positive.csv", pd.concat(controls_table, ignore_index=True), check)
    bd.publish("third.csv", leave_one(tests), check)
    cols = ["enough", "repeats", "plate_repeats", "passes", "level_and_response"]
    result = trials.groupby("panel")[cols].sum().reset_index()
    bd.publish("filters.csv", result, check)
    print(result.to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    run(args.folder, args.check)
