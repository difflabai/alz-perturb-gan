"""Repeat the primary fits without the one small trial flagged in the input review."""

import argparse
import json
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_fit as a
    from linked_fit import HERE, OUT, publish, stamp
require_local(a)
CASE = "NCT05310071"


def data():
    x = a.panel()
    if (x.trial == CASE).sum() != 1:
        raise ValueError("Missing specified study")
    key = x.loc[x.trial == CASE, "key"].item()
    if (x.key == key).sum() != 1:
        raise ValueError("Removed drug has other trials")
    return x, key


def split(x, key, k):
    real, held = a.split(x, k, "full")
    train = real[real.key != key]
    q = held[held.key != key]
    if not len(q) or len(train) + len(q) != len(x) - 1 or set(train.key) & set(q.key):
        raise ValueError("Bad split")
    return train, q


def fingerprint():
    return {
        "prior": a.fingerprint(),
        "removed": CASE,
        "review": stamp(HERE / "LINKED_REVIEW.md"),
        "code": stamp(HERE / "linked_exclude.py"),
    }


def tasks(x):
    return [(k, i) for k in a.folds(x) for i in a.SEEDS]


def train(cache, index):
    x, key = data()
    k, i = tasks(x)[index]
    tr, q = split(x, key, k)
    raw, d = a.fit(tr, q, a.PRIMARY, i)
    obj = {
        "job": index,
        "inputs": fingerprint(),
        "pred": raw.to_dict("records"),
        "diag": d.to_dict("records"),
    }
    publish(cache / f"minus-{index}.json", obj, False)
    print(CASE, k, i, "complete", flush=True)


def assemble(cache, check):
    x, key = data()
    result = {"small_models": [], "small_moments": [], "small_simple": []}
    for j, (k, i) in enumerate(tasks(x)):
        t = json.loads((cache / f"minus-{j}.json").read_text())
        if t["inputs"] != fingerprint() or t["job"] != j:
            raise ValueError("Wrong retest")
        result["small_models"].append(
            pd.DataFrame(t["pred"]).assign(fold=k, size="full")
        )
        result["small_moments"].append(
            pd.DataFrame(t["diag"]).assign(fold=k, size="full")
        )
        if i == a.SEEDS[0]:
            tr, q = split(x, key, k)
            result["small_simple"].append(a.simple(tr, q).assign(fold=k, size="full"))
    for name, parts in result.items():
        publish(OUT / (name + ".csv"), pd.concat(parts, ignore_index=True), check)
    publish(
        OUT / "small.json",
        {
            "inputs": fingerprint(),
            "hashes": {n: stamp(OUT / (n + ".csv")) for n in result},
        },
        check,
    )
    locked()


def locked():
    x, key = data()
    names = ("small_models", "small_moments", "small_simple")
    if json.loads((OUT / "small.json").read_text()) != {
        "inputs": fingerprint(),
        "hashes": {n: stamp(OUT / (n + ".csv")) for n in names},
    }:
        raise ValueError("Changed predictions")
    raw, d, b = [a.read(OUT / (n + ".csv")).astype({"fold": str}) for n in names]
    want = set(x.trial) - {CASE}
    if (
        len(b) != len(want)
        or set(b.trial) != want
        or set(raw.trial) != want
        or len(d) != len(tasks(x)) * len(a.STEPS)
    ):
        raise ValueError("Lost predictions")
    for k, i in tasks(x):
        tr, q = split(x, key, k)
        expected = a.simple(tr, q).assign(fold=k, size="full")
        pd.testing.assert_frame_equal(
            b[b.fold == k].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
        )
        for step in a.STEPS:
            row = raw[(raw.fold == k) & (raw.seed == i) & (raw.step == step)]
            if (
                set(row.trial) != set(q.trial)
                or len(row) != len(q)
                or set(row.method) != {a.PRIMARY}
            ):
                raise ValueError("Fit missing")
    return x[x.key != key], raw, d, b


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--index", type=int, nargs="+", choices=range(8))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.index:
        if not args.wheel or not args.cache or args.check:
            cli.error("Wheel and cache required")
        a.release.audit(args.wheel)
        for i in args.index:
            train(args.cache, i)
    elif args.cache:
        assemble(args.cache, args.check)
    elif args.check:
        locked()
    else:
        cli.error("Supply the cache or --check")
