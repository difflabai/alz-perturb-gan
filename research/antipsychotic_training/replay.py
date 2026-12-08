"""Restore all trained generators and compare original forecasts with fresh draws."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_medication import SPEC_FILE, archive
from medication_data import FEATURES, HERE, split, table
from predict_medication import generated, weights_at_cutoff

sys.path.append(str(HERE.parent / "exercise_memory"))
from train import seeded_cpu_rng
from verify import restore


def replay(cache, write, balanced=False):
    prefix = "balanced_" if balanced else ""
    torch.set_num_threads(1)
    cpus = os.sched_getaffinity(0)
    spec = json.loads(SPEC_FILE.read_bytes())
    rows = []
    for block in (1, 2, 3):
        d, h = split(cache, block)
        x = h[FEATURES].fillna(d[FEATURES].median()).to_numpy(float)
        frame = pd.read_csv(HERE / f"{prefix}forecasts_block{block}.csv")
        for v in spec["variants"]:
            seeds = []
            for s in spec["seeds"]:
                with np.load(archive(block, v, s, balanced)) as a, seeded_cpu_rng(s):
                    model = restore(a, spec, v, s, cpus)
                    orig, fresh = [
                        model.sample(0, 4096, seed=offset + s).astype(np.float32)
                        for offset in (8003, 9003)
                    ]
                    np.testing.assert_array_equal(orig, a["draws_3000"])
                    assert not np.array_equal(orig, fresh)
                    seeds.append([generated(a, draw, x) for draw in [orig, fresh]])
            orig, fresh = np.mean(seeds, axis=0)
            old = (
                frame[frame.method.eq(prefix + v + "_3000")]
                .set_index("id")
                .loc[h.index]
            )
            np.testing.assert_allclose(orig, old.score, atol=1e-11)
            w, nw = [weights_at_cutoff(scores, len(h) // 3) for scores in (orig, fresh)]
            np.testing.assert_allclose(w, old.selected, atol=1e-11)
            rows.append(
                {
                    "block": block,
                    "variant": v,
                    "people": len(h),
                    "mean_absolute_probability_change": abs(orig - fresh).mean(),
                    "places_reassigned": abs(w - nw).sum() / 2,
                }
            )
    table(pd.DataFrame(rows), f"{prefix}redraw.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    replay(a.cache, a.write, a.balanced)
