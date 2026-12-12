"""Fit and replay the matched microglia models without endothelial outcomes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "human_targets/cells"))
from paired import SEEDS, age_strata, configuration, groups, predictions, reduced

TYPES = ("microglia", "endothelium")
JOIN = ["CLDN5", "OCLN", "TJP1"]
TRANSPORT = ["ABCB1", "SLC2A1", "MFSD2A"]
GENES = ["PLA2G7", *JOIN, *TRANSPORT, "EPHX2", "PDE3A", "PDE3B", "HPRT1", "TBP"]


def save(name, data, write=False):
    if name.endswith(".json"):
        txt = json.dumps(data, allow_nan=False, indent=2) + "\n"
    else:
        txt = data.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(txt)
    elif txt != path.read_text():
        raise ValueError("Mismatch " + name)


def match(data):
    a, b = (data[k][1] for k in TYPES)
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Multiple rows per donor")
    both = a.index.intersection(b.index, sort=False).sort_values()
    if len(both) == 0 or not a.loc[both].equals(b.loc[both]):
        raise ValueError("No matching sample or metadata changed")
    return both


def inputs(folder, write=False):
    torch.set_num_threads(1)
    configuration()
    raw = {k: groups(folder, k, include_depth=True) for k in TYPES}
    shared = match(raw)
    df = raw["microglia"][1].loc[shared]
    y = df.diagnosis.eq("Alzheimer").to_numpy(dtype=int)
    if set(df.sex) != {"female", "male"}:
        raise ValueError("Sex categories")
    age = age_strata(df.development_stage)
    sex = df.sex.eq("female").astype(int).to_numpy()
    if len(y) != 215 or y.sum() != 111:
        raise ValueError("Different paired sample")
    meta = pd.DataFrame(
        {"case": y, "age": np.minimum(age, 80), "top": age >= 80, "female": sex}
    )
    splits = StratifiedKFold(n_splits=3, shuffle=True, random_state=20261212)
    fold = np.full(len(y), -1, dtype=int)
    for i, (_, test) in enumerate(splits.split(np.arange(len(y)), y * 2 + sex)):
        fold[test] = i
    meta["fold"] = fold
    receipt = {"people": len(y), "cases": int(y.sum()), "controls": int((1 - y).sum())}
    x = {}
    for name, (frame, m, n, key, depth) in raw.items():
        take = m.index.get_indexer(shared)
        if (
            min(take) < 0
            or not set(GENES).issubset(frame.columns)
            or not frame.columns.is_unique
        ):
            raise ValueError("Incomplete join")
        rows = frame.iloc[take].reset_index(drop=True)
        meta[name + "_n"] = n[take]
        meta[name + "_depth"] = depth[take]
        digest = hashlib.sha256()
        for a in (
            y,
            sex,
            age,
            fold,
            n[take],
            depth[take],
            rows.columns.to_numpy(dtype=str),
            rows.to_numpy(),
        ):
            digest.update(np.ascontiguousarray(a).tobytes())
        receipt[name] = {
            "nuclei": int(n.sum()),
            "donors": len(m),
            "excluded": len(m) - len(y),
            "included_nuclei": int(n[take].sum()),
            "selection_sha256": key,
            "paired_sha256": digest.hexdigest(),
        }
        x[name] = rows
    if not x["microglia"].columns.equals(x["endothelium"].columns):
        raise ValueError("Different genes")
    save("receipt.json", receipt, write)
    return meta, x


def space(x, meta, i):
    return reduced(
        "microglia-" + str(i),
        x,
        meta.case.to_numpy(),
        np.arange(len(meta)),
        np.flatnonzero(meta.fold != i),
        np.flatnonzero(meta.fold == i),
    )[0]


def fit(folder, folds, train, write):
    meta, x = inputs(folder, write)
    print(meta.groupby("fold").case.agg(["size", "sum"]), flush=True)
    for i in folds:
        s = space(x["microglia"], meta, i)
        for seed in SEEDS:
            print(s.name, seed, flush=True)
            predictions(s, HERE, seed, train)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--folds", nargs="*", type=int, choices=range(3), default=list(range(3))
    )
    p.add_argument("--train", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    fit(args.folder, args.folds, args.train, args.write)
