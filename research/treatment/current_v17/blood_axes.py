"""Construct disease directions using training samples only and prepare fixed-order inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import blood_data as bd
import blood_fit as bf
import blood_vehicle as bv
import context_data as cd
from reconstruct import coefficient
from v17 import HERE, SEEDS, STEPS

B = bd.B
FINAL = STEPS[-1]
FULL = "full"
COMMON = ("generated", "direct", "projected", "complete")
TISSUE = tuple("tissue_" + k for k in cd.PAIRS)
STATES = ("vehicle", "tissue", *(f"{n}_{name}" for n in bd.TRAIN for name in COMMON))


def diff(x, y):
    if set(y) != {0, 1}:
        raise ValueError("Missing training class")
    return x[y == 1].mean(0) - x[y == 0].mean(0)


def unit(x):
    z = np.asarray(x, dtype=float)
    z = z - z.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    if (norm <= 1e-12).any() or not np.isfinite(norm).all():
        raise ValueError("Undefined score")
    return z / norm


def outputs(n, x, y, genes, i, size, tr, te):
    name = bf.fold(n, i, size)
    sp = bf.space(x, y, genes, tr, te, name)
    use = np.isin(sp.donor, tr)
    np.testing.assert_array_equal(sp.donor[use], tr)
    z = sp.coord[use].astype(float)
    beta = coefficient(z, x[tr])
    direct = diff(x[tr], y[tr])
    reduced = diff(z, y[tr])
    ret = {"direct": direct, "projected": reduced @ beta}
    qc = []
    coords = {}
    for seed in SEEDS:
        with np.load(bf.path(name, seed), allow_pickle=False) as state:
            status = bf.verify(state, name, seed, sp.signature())
            if status != "completed":
                raise ValueError(f"Failed seed {name} {seed}, halt primary comparison")
            for step in STEPS:
                generated = state[f"support_{step}"].astype(float).mean(1)
                change = generated[1] - generated[0]
                coords[step, seed] = change
                pred = change @ beta
                if step == FINAL:
                    ret[f"seed_{seed}"] = pred
                qc.append(
                    {
                        "train": n,
                        "fold": i,
                        "size": size,
                        "seed": seed,
                        "updates": step,
                        "n0": int((y[tr] == 0).sum()),
                        "n1": int((y[tr] == 1).sum()),
                        "held": len(te),
                        "direct_cosine": unit(pred) @ unit(direct),
                        "projection_cosine": unit(pred) @ unit(ret["projected"]),
                        "projection_direct": unit(ret["projected"]) @ unit(direct),
                        "retained": np.linalg.norm(change) / np.linalg.norm(reduced),
                        "step_error": np.linalg.norm(change - reduced),
                    }
                )
    for step in STEPS:
        tag = "generated" if step == FINAL else f"updates_{step}"
        ret[tag] = np.mean([coords[step, s] for s in SEEDS], axis=0) @ beta
    return ret, qc


def fixed(folder, genes):
    counts = bv.vehicle(folder).loc[:, genes]
    if len(counts) != 3 or not counts.sum(axis=1).gt(0).all():
        raise ValueError("Missing donor")
    base = np.log1p(counts.div(counts.sum(axis=1), axis=0) * 1543).mean(axis=0)
    old = cd.read(cd.OUT / "profiles.csv.gz").set_index("gene", verify_integrity=True)
    return base, old.loc[genes, "generated"]


def inputs(folder, genes, views):
    base, old = fixed(folder, genes)
    reference = base.rank(pct=True, method="average")
    values = np.sort(base.to_numpy())[::-1]
    data = {"vehicle": base, "tissue": old}
    for n in bd.TRAIN:
        for method in COMMON:
            key = f"{n}_{method}"
            order = (
                (reference + views[f"{n}_full_{method}"])
                .sort_values(ascending=False, kind="stable")
                .index
            )
            data[key] = pd.Series(values, index=order).reindex(genes)
            np.testing.assert_array_equal(np.sort(data[key].values)[::-1], values)
    if tuple(data) != STATES:
        raise ValueError("States changed")
    return pd.DataFrame(data, index=genes).rename_axis("gene").reset_index()


def run(folder, check):
    cd.frozen()
    bf.lock(folder, True)
    views = {}
    details = []
    for n in bd.TRAIN:
        x, y, genes = bd.load_training(folder, n)
        by_size = {s: [] for s in bf.FRACTIONS}
        for i, size, tr, te in bf.subsets(y, n):
            out, qc = outputs(n, x, y, genes, i, size, tr, te)
            details.extend(qc)
            by_size[size].append(out)
        for size, records in by_size.items():
            if len(records) != 3:
                raise ValueError("Missing split")
            for k in records[0]:
                views[f"{n}_{size}_{k}"] = np.mean([a[k] for a in records], axis=0)
        views[f"{n}_full_complete"] = diff(x, y)
        np.testing.assert_allclose(
            views[f"{n}_full_generated"],
            (views[f"{n}_full_seed_22"] + views[f"{n}_full_seed_251"]) / 2,
            atol=1e-12,
        )
    previous = (
        cd.read(cd.OUT / "differences.csv.gz")
        .set_index("gene", verify_integrity=True)
        .loc[genes]
    )
    views.update({"tissue_" + k: previous[k].to_numpy() for k in cd.PAIRS})
    panel = pd.DataFrame(views, index=genes).rename_axis("gene").reset_index()
    unit(panel.iloc[:, 1:].to_numpy().T)
    bd.publish("axes.csv.gz", panel, check)
    bd.publish("tracking.csv", pd.DataFrame(details), check)
    bd.publish("profiles.csv.gz", inputs(folder, genes, views), check)
    bd.publish("compounds.csv", bv.candidates(), check)
    names = [
        "blood_axes.py",
        "reconstruct.py",
        "blood/models.json",
        "blood/axes.csv.gz",
        "blood/tracking.csv",
        "blood/profiles.csv.gz",
        "blood/compounds.csv",
        "../donor_check/blood_wells.csv.gz",
        "../donor_check/raw.csv",
        "../parent_levels/current.csv",
        "context/profiles.json",
    ]
    bd.publish("directions.json", {f: cd.stamp(HERE / f) for f in names}, check)
    print("Locked", len(views), "directions and", len(STATES), "profiles")


def frozen():
    cd.frozen()
    for manifest, key in (("directions.json", False), ("models.json", True)):
        hashes = json.loads((B / manifest).read_text())
        for p, expected in (hashes["sha256"] if key else hashes).items():
            if cd.stamp(HERE / p) != expected:
                raise ValueError(f"Drift in {p}")
    return cd.read(B / "axes.csv.gz").set_index("gene", verify_integrity=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)
