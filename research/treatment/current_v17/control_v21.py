"""Test the new recipe against planted and zero displacements before fitting real donors."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from balance import assess, fit, one_model, synthetic
from v17 import HERE, SEEDS, STEPS, VERSION, WHEEL_SHA256, configuration

MODES = ("alternating", "separate")
FILE = HERE / "v21_controls.csv"


def challenge(space, seed, mode, steps=STEPS):
    cfg = configuration()
    if (
        VERSION != "0.19.0"
        or cfg["recipe"] != "unified_v17"
        or mode not in MODES
        or seed not in SEEDS
    ):
        raise ValueError("Unregistered experiment")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return fit(space, seed, mode, steps, model=partial(one_model, challenger=True))


def control(seed, mode, positive):
    space = synthetic(positive)
    keep = np.isin(space.donor, space.test)
    held = np.stack([space.coord[keep & (space.labels == j)] for j in (0, 1)])
    base = {
        "release": VERSION,
        "wheel": WHEEL_SHA256,
        "recipe": "unified_v21",
        "mode": mode,
        "seed": seed,
        "test": space.name,
    }
    try:
        state = challenge(space, seed, mode)
    except torch.linalg.LinAlgError:
        return pd.DataFrame([{**base, "status": "LinAlgError", "updates": 0}])
    return pd.DataFrame(
        [
            {
                **base,
                "status": "completed",
                "updates": n,
                **assess(state[f"support_{n}"], held),
            }
            for n in STEPS
        ]
    )


def allowed(df):
    eligible = []
    if (
        set(df["mode"]) != set(MODES)
        or not df.recipe.eq("unified_v21").all()
        or not df.release.eq(VERSION).all()
        or not df.wheel.eq(WHEEL_SHA256).all()
    ):
        raise ValueError("Settings changed")
    for mode in MODES:
        x = df.loc[df["mode"].eq(mode)]
        if set(zip(x["test"], x.seed)) != {
            (t, s) for t in ("shift", "null") for s in SEEDS
        }:
            raise ValueError("Incomplete tests")
        if not x.status.eq("completed").all():
            continue
        if (
            len(x) != 4 * len(STEPS)
            or x.duplicated(["test", "seed", "updates"]).any()
            or set(x.updates) != set(STEPS)
        ):
            raise ValueError("Missing control")
        final = x[x.updates.eq(STEPS[-1])]
        shift = final[final["test"].eq("shift")]
        null = final[final["test"].eq("null")]
        if not (np.allclose(shift.expected, 2) and np.allclose(null.expected, 0)):
            raise ValueError("Invalid control truth")
        if (
            shift["size"].between(1.4, 2.6).all()
            and shift.cosine.ge(0.9).all()
            and null["size"].ge(0).all()
            and null["size"].lt(0.5).all()
        ):
            eligible.append(mode)
    return eligible


def read(path):
    return pd.read_csv(
        path, keep_default_na=False, na_values=[""], float_precision="round_trip"
    )


def serialized(x):
    return x.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()

    def path(m, s, t):
        return a.folder / f"{m}-{s}-{t}.csv"

    if not a.collect:
        a.folder.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            if a.mode and mode != a.mode:
                continue
            for seed in SEEDS:
                if a.seed and seed != a.seed:
                    continue
                for test in (1, 0):
                    result = control(seed, mode, test)
                    path(mode, seed, test).write_bytes(serialized(result))
                    print(
                        mode,
                        seed,
                        test,
                        result.iloc[-1][["status", "updates"]].to_list(),
                        float(result.iloc[-1].get("size", np.nan)),
                        flush=True,
                    )
    if a.collect or (a.mode is None and a.seed is None):
        df = pd.concat(
            [read(path(m, s, t)) for m in MODES for s in SEEDS for t in (1, 0)],
            ignore_index=True,
        )
        print("Advance", allowed(df))
        if a.check:
            if FILE.read_bytes() != serialized(df):
                raise ValueError("Control output changed")
        else:
            FILE.write_bytes(serialized(df))


if __name__ == "__main__":
    main()
