"""Post hoc, refit the primary ensemble with the single out-of-range source value capped."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fit import SPEC_FILE, fit_distribution
from forecast import PRIMARY, TARGETS, allocation, generated
from score import contrast
from source import DR, HERE, baseline, features, outcome, table, training


def fit_capped(cache, seed, write):
    src, raw, _ = training(cache, "training")
    assert src.index[raw[:, 2] > 10].tolist() == [4]
    raw[:, 2] = np.minimum(raw[:, 2], 10)
    meta = {
        "source_rows": src.index.to_numpy(),
        "input_sha256": np.array(
            hashlib.sha256(raw.astype("<f8").tobytes()).hexdigest()
        ),
    }
    fit_distribution(
        raw,
        meta,
        "primary",
        seed,
        HERE / "capped_weights" / f"training-primary-{seed}.npz",
        write,
    )


def compare(cache, seeds, write):
    d = baseline(cache)
    target = d[d.arm.isin(TARGETS)]
    models = []
    for seed in seeds:
        with np.load(HERE / "capped_weights" / f"training-primary-{seed}.npz") as a:
            models.append(generated(a, a["draws_3000"], features(target)))
    pred = np.mean(models, axis=0)
    w = allocation(pred)
    f = pd.read_csv(HERE / "forecasts.csv").set_index("sheet_row")
    original = f[f.method == PRIMARY].loc[target.index, "priority"].to_numpy()
    ridge = f[f.method == "training_ridge"].loc[target.index, "priority"].to_numpy()
    y = outcome(cache, target.index, ["DR Po"])["DR Po"].to_numpy()
    exc = (target.arm == TARGETS[1]).to_numpy()
    delta = y - target[DR].to_numpy()
    table(
        pd.DataFrame({"sheet_row": target.index, "predicted": pred, "priority": w}),
        "capped_forecasts.csv",
        write,
    )
    comparisons = []
    for label, ref in [("random", 0.5), ("ridge", ridge), ("frozen_primary", original)]:
        gain = (w - ref) * delta
        comparisons.append({"reference": label, **contrast(gain[exc], gain[~exc])})
    table(pd.DataFrame(comparisons), "capped_contrasts.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    seeds = json.loads(SPEC_FILE.read_bytes())["seeds"]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(fit_capped, args.cache, s, args.write) for s in seeds]
        for f in futures:
            f.result()
    compare(args.cache, seeds, args.write)
