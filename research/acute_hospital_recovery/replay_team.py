"""Restore each final model and compare priorities under fresh latent samples."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_team import SPEC_FILE, archive
from forecast_team import generated, weights_at_cutoff
from team_data import ARMS, FEATURES, HERE, eligible, load, table

sys.path.append(str(HERE.parent / "exercise_memory"))
from train import seeded_cpu_rng
from verify import restore


def replay(cache, write):
    spec = json.loads(SPEC_FILE.read_bytes())
    torch.set_num_threads(1)
    cpu = os.sched_getaffinity(0)
    d = load(cache)
    f = pd.read_csv(HERE / "forecasts.csv", float_precision="round_trip")
    rows = []
    for source, target in zip(ARMS, reversed(ARMS), strict=True):
        held = eligible(d, target)
        x = held[FEATURES].to_numpy(float)
        for variant in spec["variants"]:
            seeds = []
            for seed in spec["seeds"]:
                with np.load(archive(source, variant, seed)) as a, seeded_cpu_rng(seed):
                    model = restore(a, spec, variant, seed, cpu)
                    old, fresh = [
                        model.sample(0, 4096, seed=offset + seed).astype(np.float32)
                        for offset in [8003, 9003]
                    ]
                    np.testing.assert_array_equal(a["draws_3000"], old)
                    assert not np.array_equal(old, fresh)
                    seeds.append([generated(a, old, x), generated(a, fresh, x)])
            original, redraw = np.mean(seeds, axis=0)
            expected = (
                f[(f.ward == target) & (f.method == f"{variant}_3000")]
                .set_index("study_number")
                .loc[held.index]
            )
            np.testing.assert_allclose(original, expected.score, atol=1e-12)
            w, wf = [weights_at_cutoff(v, len(held) // 2) for v in [original, redraw]]
            np.testing.assert_allclose(w, expected.priority, atol=1e-12)
            rows.append(
                {
                    "target": target,
                    "variant": variant,
                    "participants": len(held),
                    "mean_absolute_shift": abs(redraw - original).mean(),
                    "slots_reassigned": abs(w - wf).sum() / 2,
                    "original_unique": len(np.unique(original)),
                    "fresh_unique": len(np.unique(redraw)),
                }
            )
    table(pd.DataFrame(rows), "redraw.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    replay(a.cache, a.write)
