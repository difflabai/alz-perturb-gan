"""Restore every generator and compare old and new WHELD offers."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit_wheld import SPEC_FILE, archive
from offer import data, generated, weights_at_cutoff
from wheld_data import HERE, directory, save

sys.path.append(str(HERE.parent / "exercise_memory"))
from train import seeded_cpu_rng
from verify import restore


def replay(cache, write, block=3):
    torch.set_num_threads(1)
    _, d, x = data(cache, block)
    saved = (
        pd.read_csv(directory(block) / "resident_forecasts.csv")
        .set_index("id")
        .loc[d.index]
    )
    offers = pd.read_csv(directory(block) / "home_offers.csv")
    cpus = os.sched_getaffinity(0)
    spec = json.loads(SPEC_FILE.read_bytes())
    rows = []
    for variant in spec["variants"]:
        preds = {}
        for arm in (0, 1):
            both = []
            for seed in spec["seeds"]:
                with (
                    np.load(archive(arm, variant, seed, block)) as a,
                    seeded_cpu_rng(seed),
                ):
                    model = restore(a, spec, variant, seed, cpus)
                    orig, fresh = [
                        model.sample(0, 4096, seed=k + seed).astype(np.float32)
                        for k in (8003, 9003)
                    ]
                    np.testing.assert_array_equal(orig, a["draws_3000"])
                    assert not np.array_equal(orig, fresh)
                    both.append([generated(a, draw, x) for draw in (orig, fresh)])
            preds[arm] = np.mean(both, axis=0)
            np.testing.assert_allclose(
                preds[arm][0], saved[f"{variant}_3000_arm{arm}"], atol=1e-10
            )
        score = (
            pd.DataFrame(
                (preds[1] - preds[0]).T, index=d.index, columns=["original", "fresh"]
            )
            .groupby(d.home)
            .mean()
        )
        old, new = [weights_at_cutoff(score[col], len(score) // 2) for col in score]
        expected = (
            offers[offers.method == f"{variant}_3000"]
            .set_index("home")
            .loc[score.index]
        )
        np.testing.assert_allclose(old, expected.offer)
        for home, row in score.iterrows():
            i = score.index.get_loc(home)
            rows.append(
                {
                    "home": home,
                    "variant": variant,
                    "original_effect": row.original,
                    "fresh_effect": row.fresh,
                    "original_offer": old[i],
                    "fresh_offer": new[i],
                }
            )
    save(pd.DataFrame(rows), "fresh_offers.csv", write, block)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--block", type=int, choices=[1, 2, 3], default=3)
    a = p.parse_args()
    replay(a.cache, a.write, a.block)
