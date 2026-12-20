"""Reconstruct equal-weight plates. Score development and first plates in isolation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import context_data as cd
from repeat_roster import (
    ADD,
    DOSE,
    HERE,
    LEVEL,
    OLD,
    OUT,
    PLAN,
    PLATE,
    D,
    read,
    roster,
    save,
)

PINS = {
    OLD: (
        "2f0a16f5885ee91a48aa3ec022e746337c58c1e81a2691d4791b344fbf1b81c3",
        "ccaaab753ac4c26eab4f616df43bb2f4bdfa69fd171e0e237eff46fd079de015",
    ),
    ADD: (
        "fce216d91fb687effe8f8a13945a980887ac9f736fece78465fa20cfac495c2e",
        "3c810906778f1b6a3e2554ee02cc1af2d8e3dbbc3c06a04fffb2ebcb9886de87",
    ),
    "controls": (
        "67a7117e7b27afe3fe906cb2b363145b2987dca0bf78bf929b99eda5d65620f1",
        "d3916c4e6123d625d613e88ec069f2bf1a49d34c784eb6a9523642d3d0bf0c40",
    ),
}
CORE = ["direct", "projected", "generated", "blend", "legacy", "separate"]
AIR = ["air_direct", "air_projected", "air_generated", "air_blend"]
ALL = CORE + (AIR if D == "copd" else [])
COLUMNS = PLATE + ["rna_well", "sample_id", "qc_pass", "profile_pass", "study"]
PLATE_INFO = PLATE + ["rank", "controls", "wells", "detections", "least", "most"]


def ranks(plate):
    return hashlib.sha256(("well-review-20261216|" + plate).encode()).hexdigest()


def archive(folder, source, genes, samples):
    kind = "controls" if source == "controls" else "instances"
    with np.load(folder / (kind + ".npz"), allow_pickle=False) as b:
        x = b["values"]
        ids = b["ids"]
        np.testing.assert_array_equal(genes, b["genes"])
        if (
            tuple(hashlib.sha256(t.tobytes()).hexdigest() for t in (x, ids))
            != PINS[source]
        ):
            raise ValueError("Changed reads, sample order or IDs")
        if (
            not pd.Index(ids).is_unique
            or x.shape != (len(ids), len(genes))
            or x.dtype != np.float32
        ):
            raise ValueError("Malformed input")
        ix = pd.Index(ids).get_indexer(samples)
        if not samples.is_unique or (ix < 0).any():
            raise ValueError("Misaligned samples")
        v = x[ix].astype(float)
        if not np.isfinite(v).all() or (v == -666).any():
            raise ValueError("Missing measurements")
        return v


def group(w, x, by):
    if len(x) != len(w) or w[by].isna().any().any():
        raise ValueError("Missing labels")
    a = pd.DataFrame(x)
    for k in by:
        a[k] = w[k].to_numpy()
    b = a.groupby(by, sort=True).mean()
    return b.index.to_frame(index=False), b.to_numpy()


def reads(w, x):
    if w.groupby(["rna_plate", "rna_well"])[LEVEL].nunique().max().max() > 1:
        raise ValueError("Two interventions in a well")
    if not w.qc_pass.eq(1).all():
        raise ValueError("Including failed well")
    a, v = group(w, x, PLATE + ["rna_well"])
    p, z = group(a, v, PLATE)
    stats = w.groupby(PLATE).agg(
        wells=("rna_well", "nunique"),
        detections=("sample_id", "size"),
        least=("profile_pass", "min"),
        most=("profile_pass", "max"),
    )
    return p.join(stats, on=PLATE, validate="1:1"), z


def material():
    cd.frozen()
    previous = read(
        "repurpose/contrasts.csv.gz", ["gene", "direct", "separate"]
    ).set_index("gene")
    db = read(HERE / "context/differences.csv.gz").set_index("gene")
    if not previous.index.is_unique or not db.index.is_unique:
        raise ValueError("Duplicate gene")
    old = previous.rename(columns={"direct": "legacy"})
    shared = old.join(db[list(cd.PAIRS)], how="inner").dropna()
    if D == "copd":
        import airway_direction as ad

        bank = ad.read()
        ix = shared.index.intersection(bank[0])
        for method, k in zip((ad.RAW, ad.MAP, ad.PG), AIR[:3], strict=True):
            # This bank already points from disease toward control.
            shared.loc[ix, k] = -ad.decode(bank, method, "all", ix)
    if len(previous) != 978 or len(shared) < 700:
        raise ValueError("Landmark overlap")
    return previous, shared


def unit(x):
    a = np.asarray(x, float)
    v = a - a.mean(-1, keepdims=True)
    scale = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(v).all() or (scale < 1e-20).any():
        raise ValueError("Missing or constant profile")
    return v / scale


def scores(x, genes, ref):
    out = {}
    for prefix, names in [("", CORE), ("air_", AIR)]:
        if prefix + "direct" not in ref:
            continue
        cols = [k for k in names if k != prefix + "blend"]
        table = ref.loc[ref.index.intersection(genes), cols].dropna()
        ix = pd.Index(genes).get_indexer(table.index)
        if len(ix) < 100 or min(ix) < 0:
            raise ValueError("Gene overlap too small")
        axis = unit(table.to_numpy().T)
        a = np.empty((len(x), len(cols)))
        for i in range(0, len(x), 512):
            a[i : i + 512] = -unit(x[i : i + 512, ix]) @ axis.T
        out.update(zip(cols, a.T, strict=True))
        out[prefix + "blend"] = (out[prefix + "direct"] + out[prefix + "generated"]) / 2
    return pd.DataFrame(out)[ALL]


def verify_legacy(info, x, previous, expected):
    t = info[PLATE].merge(expected, on=PLATE, how="left", validate="1:1")
    for k in previous:
        y = previous[k].dropna()
        j = previous.index.get_indexer(y.index)
        for i in range(0, len(x), 512):
            a = -unit(x[i : i + 512, j]) @ unit(y.to_numpy())
            np.testing.assert_allclose(a, t[k].iloc[i : i + 512], atol=1e-10, rtol=0)


def solvent(folder, c, genes):
    c = c[c.qc_pass == 1].reset_index(drop=True)
    x = archive(folder, "controls", genes, c.sample_id)
    w, a = group(c, x, ["rna_plate", "rna_well"])
    p, b = group(w, a, ["rna_plate"])
    return p.rna_plate, w.groupby("rna_plate").size(), b


def assign(x, src):
    t = read(src + "plates.csv.gz", PLATE_INFO)
    if not t.rna_plate.map(ranks).eq(t["rank"]).all() or t.duplicated(PLATE).any():
        raise ValueError("Changed split or repeated plate")
    t = t.sort_values([*LEVEL, "rank", "rna_plate"], ignore_index=True)
    t["order"] = t.groupby(LEVEL).cumcount() + 1
    test = x[(x.set == "test") & (x.origin == ("listed" if src == OLD else "wider"))]
    chosen = t.merge(test[LEVEL + ["plates"]], on=LEVEL, validate="m:1")
    if (
        not chosen.groupby(LEVEL)
        .order.max()
        .sort_index()
        .equals(test.set_index(LEVEL).plates.sort_index().astype(int))
    ):
        raise ValueError("Missing repeats")
    chosen["role"] = np.where(chosen.order == 1, "first", "later")
    if src == OLD:
        dev = t[t.key.isin(x.key[x.set == "development"]) & t[DOSE].eq(10)].copy()
        dev["plates"] = dev.groupby(LEVEL).order.transform("max")
        dev["role"] = "calibration"
        if dev.key.nunique() != x.key[x.set == "development"].nunique():
            raise ValueError("Calibration coverage")
        chosen = pd.concat([chosen, dev], ignore_index=True)
    return chosen


def collect(x, src, folder, previous, later=False):
    a = assign(x, src)
    if not later:
        a = a[a.role != "later"]
    w = read(src + ("well_scores.csv.gz" if src == OLD else "wells.csv.gz"), COLUMNS)
    if not w.study.eq(D).all() or not w.qc_pass.isin([0, 1]).all():
        raise ValueError("Wrong study or invalid QC")
    w = w[w.qc_pass == 1].merge(a[PLATE], on=PLATE, validate="m:1")
    p, v = reads(w, archive(folder, src, previous.index, w.sample_id))
    ix = a.set_index(PLATE).reindex(pd.MultiIndex.from_frame(p[PLATE])).reset_index()
    pd.testing.assert_frame_equal(p, ix[p.columns], check_exact=True)
    if len(a) != len(p):
        raise ValueError("Missing plate")
    verify_legacy(
        p, v, previous, read(src + "plates.csv.gz", PLATE + ["direct", "separate"])
    )
    return ix, v


def inventory():
    paths = [
        HERE / q
        for q in [
            "repeat_roster.py",
            "repeat_measures.py",
            "context/profiles.json",
            "context/differences.csv.gz",
            "REPEAT_PLAN.md",
            "repeated/allocation.csv.gz",
            "repeated/pairs.csv",
        ]
    ]
    return {str(p.relative_to(HERE)): cd.stamp(p) for p in paths}


def frozen():
    t = json.loads((OUT / "first.json").read_text())
    if t["inputs"] != inventory() or t["plan"] != PLAN:
        raise ValueError("First plate inputs changed")
    for k, h in t["outputs"].items():
        if cd.stamp(OUT / k) != h:
            raise ValueError("Changed first plate scores")


def first(listed, wide, check):
    x = roster()
    save("allocation.csv.gz", x, True)
    old, axes = material()
    a, v = collect(x, OLD, listed, old)
    b, u = collect(x, ADD, wide, old)
    use = a.role == "calibration"
    ids, dev = group(a[use], v[use], LEVEL)
    obs = ids.join(scores(dev, old.index, axes))
    cut = obs[ALL].quantile(0.9)
    limits = pd.DataFrame(
        {
            "method": ALL,
            "n": len(ids),
            "p90": cut.to_numpy(),
            "cut": cut.clip(lower=0.05).to_numpy(),
        }
    )
    p = pd.concat([a[~use], b], ignore_index=True)
    if (
        p.duplicated(LEVEL).any()
        or not p.order.eq(1).all()
        or not p.role.eq("first").all()
        or set(p.key) & set(ids.key)
    ):
        raise ValueError("Split failure")
    q = p.join(scores(np.concatenate([v[~use], u]), old.index, axes))
    sel = x[x.set == "test"][LEVEL + ["main", "highest", "high", "low"]]
    first = sel.merge(q, on=LEVEL, validate="1:1")
    if len(first) != len(sel):
        raise ValueError("Missing first plates")
    tables = {
        "directions.csv.gz": axes.reset_index(),
        "cutoffs.csv": limits,
        "development.csv.gz": obs,
        "first.csv.gz": first,
    }
    for name, t in tables.items():
        save(name, t, check)
    save(
        "first.json",
        {
            "plan": PLAN,
            "inputs": inventory(),
            "outputs": {k: cd.stamp(OUT / k) for k in tables},
        },
        check,
    )
    frozen()
    print(D, len(axes), len(ids), len(first), axes.dropna().shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("listed", type=Path)
    p.add_argument("wide", type=Path)
    p.add_argument("--check", action="store_true")
    first(**vars(p.parse_args()))
