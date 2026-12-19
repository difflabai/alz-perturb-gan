"""Require recovery of a known shift and a small gap when the two groups coincide."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from balance import assess, synthetic
from control_v21 import read, serialized
from label_fit import MIXED, MODES, RECIPES, ROOT, SINGLE, fit
from v17 import SEEDS, STEPS, VERSION, WHEEL_SHA256

ARMS = {
    recipe.split("_")[1] + "-" + mode: (recipe, mode)
    for recipe in RECIPES
    for mode in MODES
}
FILE = ROOT / "controls.csv"


def exercise(arm, seed, positive):
    recipe, mode = ARMS[arm]
    space = synthetic(positive)
    mask = np.isin(space.donor, space.test)
    held = np.stack([space.coord[mask & (space.labels == k)] for k in (0, 1)])
    state = fit(space, seed, recipe, mode)
    base = {
        "arm": arm,
        "seed": seed,
        "test": space.name,
        "release": VERSION,
        "wheel": WHEEL_SHA256,
        "first_unique": int(state.get("first_unique", 0)),
        "first_shared": int(state.get("first_shared", 0)),
    }
    rows = []
    for n in STEPS:
        if f"support_{n}" not in state:
            rows.append(
                {
                    **base,
                    "status": state["status"].item(),
                    "updates": int(state["failed_at"]),
                }
            )
            break
        if not np.all(state[f"counts_{n}"] == 32 * n):
            raise ValueError("Unequal counts")
        rows.append(
            {
                **base,
                "status": "completed",
                "updates": n,
                **assess(state[f"support_{n}"], held),
            }
        )
    return pd.DataFrame(rows)


def allowed(t):
    if (
        set(t.arm) != set(ARMS)
        or not t.release.eq(VERSION).all()
        or not t.wheel.eq(WHEEL_SHA256).all()
        or t.duplicated(["test", "seed", "arm", "updates"]).any()
    ):
        raise ValueError("Changed components or repeat fit")
    passed = []
    diffs = []
    for arm in ARMS:
        x = t[t.arm.eq(arm)]
        if set(zip(x.seed, x.test)) != {
            (seed, k) for seed in SEEDS for k in ("null", "shift")
        }:
            raise ValueError("Missing test")
        if not x.status.eq("completed").all():
            continue
        if len(x) != 4 * len(STEPS) or set(x.updates) != set(STEPS):
            raise ValueError("Incomplete fit")
        q = x[x.updates.eq(STEPS[-1])]
        shift = q[q.test.eq("shift")]
        null = q[q.test.eq("null")]
        if not np.allclose(shift.expected, 2) or not np.allclose(null.expected, 0):
            raise ValueError("Changed control")
        if (
            shift["size"].between(1.4, 2.6).all()
            and shift.cosine.ge(0.90).all()
            and null["size"].ge(0).all()
            and null["size"].lt(0.5).all()
        ):
            passed.append(arm)
    for r in RECIPES:
        a, b = [r.split("_")[1] + "-" + k for k in (SINGLE, MIXED)]
        q = t[t.updates.eq(STEPS[-1]) & t.test.eq("shift") & t.status.eq("completed")]
        errors = q.pivot(index="seed", columns="arm", values="error").reindex(
            index=SEEDS, columns=[a, b]
        )
        diffs.append(
            {
                "recipe": r,
                "alternating": a in passed,
                "mixed": b in passed,
                "improved": b in passed and (errors[a] > errors[b]).all(),
            }
        )
    return passed, pd.DataFrame(diffs)


def collect(folder, check):
    parts = [
        read(folder / f"{arm}-{seed}-{k}.csv")
        for arm in ARMS
        for seed in SEEDS
        for k in (1, 0)
    ]
    t = pd.concat(parts, ignore_index=True)
    passed, table = allowed(t)
    for name, df in [(FILE, t), (ROOT / "change.csv", table)]:
        if check:
            if name.read_bytes() != serialized(df):
                raise ValueError("Control changed")
        else:
            ROOT.mkdir(exist_ok=True)
            name.write_bytes(serialized(df))
    print("Pass", passed)
    print(table.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--seed", choices=SEEDS, type=int)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--collect", action="store_true")
    a = cli.parse_args()
    if a.cache.resolve().is_relative_to(ROOT.parents[3]):
        cli.error("Use a cache outside the checkout")
    if a.collect:
        collect(a.cache, a.check)
    else:
        a.cache.mkdir(parents=True, exist_ok=True)
        if not a.arm or not a.seed:
            cli.error("Specify --arm and --seed")
        for k in (1, 0):
            f = a.cache / f"{a.arm}-{a.seed}-{k}.csv"
            if f.exists() and not a.check:
                raise FileExistsError("Already ran this arm")
            t = exercise(a.arm, a.seed, k)
            if a.check:
                if f.read_bytes() != serialized(t):
                    raise ValueError("Changed control")
            else:
                f.write_bytes(serialized(t))
            print(
                a.arm,
                a.seed,
                k,
                t.iloc[-1][["updates", "status"]].to_list(),
                t.iloc[-1].get("size"),
                flush=True,
            )
