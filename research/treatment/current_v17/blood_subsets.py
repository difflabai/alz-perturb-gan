"""Extra training sets fixed using metadata, with identical panels and outcomes."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import blood_axes as ba
import blood_data as bd
import blood_fit as bf
from v17 import HERE, SEEDS

EX = bd.B / "subsets"
NET = EX / "models"
PLAN = {
    "copd": "796fc6f3c40444ae3c3c892d20ece4e4a4e36a96",
    "alz": "86bfa14787b5fc32adeac033d5f1b7a11f36e351",
    "osteo": "1da627a179f874584128e9fec7f1db911cdc091d",
}


def pairs(meta, y, n):
    lung = n == 324136
    age = pd.to_numeric(meta["age (years)" if lung else "age"]).to_numpy(float)
    sex = meta["Sex" if lung else "gender"].to_numpy()
    ref = np.flatnonzero(y == 0)
    case = np.flatnonzero(y == 1)

    def gaps(z):
        return np.abs(z[ref, None] - z[case][None, :])

    difference = gaps(age)
    cost = difference.copy()
    ok = sex[ref, None] == sex[case][None, :]
    if lung:
        batch = meta["microarray batch"].to_numpy()
        ok &= batch[ref, None] == batch[case][None, :]
        packs = gaps(pd.to_numeric(meta["pack years smoked"]).to_numpy(float))
        cost += packs
    else:
        ok &= difference <= 2
    penalty = cost.sum() + 1
    i, j = linear_sum_assignment(np.where(ok, cost, penalty))
    keep = ok[i, j]
    i, j = i[keep], j[keep]
    details = {
        "pairs": len(i),
        "age_mean_absolute_gap": float(difference[i, j].mean()),
        "age_max_gap": float(difference[i, j].max()),
    }
    if lung:
        details.update(
            pack_years_mean_absolute_gap=float(packs[i, j].mean()),
            pack_years_max_gap=float(packs[i, j].max()),
        )
    selected = np.sort(np.r_[ref[i], case[j]])
    if (
        not np.all(ok[i, j])
        or len(set(selected)) != len(selected)
        or (lung and len(i) != 28)
    ):
        raise ValueError("Incomplete matching")
    return selected, details


def variants(g, folder):
    for n in bd.TRAIN:
        x, y, genes = bd.load_training(folder, n)
        meta = bd.metadata(g, n)
        selected = bd.training(n, meta)
        with np.load(bd.file(folder, n), allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], selected.index)
        np.testing.assert_array_equal(y, selected)
        if n == 56815:
            data, obs, _ = bd.series(g, n, bd.dictionaries(g))
            z = bd.rank(data.loc[:, genes])
            labels = obs["bone mineral density"].eq("low BMD").to_numpy(int)
            post = obs.state.eq("postmenopausal").to_numpy()
            np.testing.assert_array_equal(x, z[post])
            np.testing.assert_array_equal(y, labels[post])
            if not np.array_equal(np.bincount(labels[~post]), [20, 20]):
                raise ValueError("Stratum change")
            yield n, "pre", z[~post], labels[~post], genes, {}
            yield n, "pooled", z, labels, genes, {}
        else:
            meta = meta.loc[selected.index]
            if n == 324136:
                use = meta["microarray batch"].isin(list("1234")).to_numpy()
                if not np.array_equal(np.bincount(y[use]), [28, 223]):
                    raise ValueError("Batch change")
                yield n, "overlap", x[use], y[use], genes, {}
            idx, gaps = pairs(meta, y, n)
            yield n, "paired", x[idx], y[idx], genes, gaps


def spaces(g, folder):
    for n, tag, x, y, genes, detail in variants(g, folder):
        for i, size, tr, te in bf.subsets(y, n):
            if size != "full":
                continue
            sp = bf.space(x, y, genes, tr, te, bf.fold(n, i, tag))
            yield n, tag, x, y, genes, detail, i, tr, te, sp


def train(g, folder, seed, check, resume):
    bf.eligible()
    NET.mkdir(parents=True, exist_ok=True)
    for *_, sp in spaces(g, folder):
        path = NET / bf.path(sp.name, seed).name
        if path.exists() and resume:
            with np.load(path, allow_pickle=False) as saved:
                bf.verify(saved, sp.name, seed, sp.signature())
            continue
        state = bf.fit(sp, seed)
        status = bf.verify(state, sp.name, seed, sp.signature())
        if check:
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != set(state) or any(
                    v.dtype != z[k].dtype
                    or v.shape != z[k].shape
                    or v.tobytes() != z[k].tobytes()
                    for k, v in state.items()
                ):
                    raise ValueError("Refit changed subset")
        else:
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as h:
                np.savez_compressed(h, **state)
            tmp.replace(path)
        print(sp.name, seed, status, flush=True)


def publish(g, folder, check=False):
    bf.eligible()
    attempts = {}
    samples = {}
    outputs = {}
    qc = []
    with patch.object(bf, "NET", NET):
        for n, tag, x, y, genes, detail, i, tr, te, sp in spaces(g, folder):
            key = f"{n}_{tag}"
            samples[key] = {**detail, "groups": np.bincount(y).tolist()}
            for seed in SEEDS:
                p = bf.path(sp.name, seed)
                with np.load(p, allow_pickle=False) as state:
                    status = bf.verify(state, sp.name, seed, sp.signature())
                attempts[p.name] = {
                    "sha256": bd.cd.stamp(p),
                    "training_sha256": sp.signature(),
                    "status": status,
                }
            out, rows = ba.outputs(n, x, y, genes, i, tag, tr, te)
            out["complete"] = ba.diff(x, y)
            qc.extend(rows)
            outputs.setdefault(key, []).append(out)
    if (
        len(attempts) != 12
        or len(outputs) != 2
        or any(len(v) != 3 for v in outputs.values())
    ):
        raise ValueError("Missing subset results")
    changes = {
        key + "_" + k: np.mean([t[k] for t in vals], 0)
        for key, vals in outputs.items()
        for k in vals[0]
    }
    bd.publish(
        "subsets/axes.csv.gz",
        pd.DataFrame(changes, index=genes).rename_axis("gene").reset_index(),
        check,
    )
    bd.publish("subsets/tracking.csv", pd.DataFrame(qc), check)
    src = [
        "BLOOD_SUBSETS.md",
        "blood_subsets.py",
        "blood_fit.py",
        "blood_axes.py",
        "blood/subsets/axes.csv.gz",
        "blood/subsets/tracking.csv",
        "blood/genes.csv.gz",
        "blood/data.json",
    ]
    bd.publish(
        "subsets/lock.json",
        {
            "plan": PLAN[bd.STUDY],
            "samples": samples,
            "sha256": {p: bd.cd.stamp(HERE / p) for p in src},
            "attempts": attempts,
        },
        check,
    )
    print(samples, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--lock", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.lock:
        publish(a.raw, a.folder, a.check)
    else:
        for s in (a.seed,) if a.seed else SEEDS:
            train(a.raw, a.folder, s, a.check, a.resume)
