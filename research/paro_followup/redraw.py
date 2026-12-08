"""Restore every final generator and compare original and new individual predictions."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit_paro import SPEC_FILE
from forecast_paro import generated, weights_at_cutoff
from paro_data import ARMS, EARLY, HERE, features, frame, save

sys.path.insert(0, str(HERE.parent / "exercise_memory"))
from train import seeded_cpu_rng
from verify import restore


def replay(cache, write):
    torch.set_num_threads(1)
    cpus = os.sched_getaffinity(0)
    spec = json.loads(SPEC_FILE.read_bytes())
    saved = pd.read_csv(HERE / "forecasts.csv")
    result = []
    for source in ARMS:
        for variant in spec["variants"]:
            estimates = {arm: [[], []] for arm in ARMS}
            for seed in spec["seeds"]:
                file = HERE / "weights" / f"{source}-{variant}-{seed}.npz"
                with np.load(file) as a, seeded_cpu_rng(seed):
                    model = restore(a, spec, variant, seed, cpus)
                    orig, fresh = [
                        model.sample(0, 4096, seed=base + seed).astype(np.float32)
                        for base in (8003, 9003)
                    ]
                    np.testing.assert_array_equal(orig, a["draws_3000"])
                    assert not np.array_equal(orig, fresh)
                    for held, pair in estimates.items():
                        target = frame(cache, EARLY, held, held=True)
                        x = features(target)
                        for preds, draw in zip(pair, (orig, fresh), strict=True):
                            preds.append(generated(a, draw, x))
            for held, pair in estimates.items():
                original, fresh = [np.mean(v, axis=0) for v in pair]
                f = saved[
                    (saved.source == source)
                    & (saved.held == held)
                    & (saved.method == f"{variant}_3000")
                ]
                target = frame(cache, ["MMSET2", "MMSET3"], held, held=True)
                f = f.set_index("ID").loc[target.index]
                np.testing.assert_allclose(
                    original, f[["expected_mmse", "risk"]], atol=1e-9
                )
                k = len(target) // 3
                old_weights = weights_at_cutoff(original[:, 1], k)
                new_weights = weights_at_cutoff(fresh[:, 1], k)
                np.testing.assert_allclose(old_weights, f.priority, atol=1e-9)
                loss = target.MMSET3 <= target.MMSET2 - 2
                result.append(
                    {
                        "source": source,
                        "variant": variant,
                        "held": held,
                        "mean_abs_risk_shift": np.abs(
                            original[:, 1] - fresh[:, 1]
                        ).mean(),
                        "mean_abs_mmse_shift": np.abs(
                            original[:, 0] - fresh[:, 0]
                        ).mean(),
                        "slots_exchanged": np.abs(old_weights - new_weights).sum() / 2,
                        "fresh_cases_found": new_weights @ loss,
                        "fresh_mmse_mae": np.abs(fresh[:, 0] - target.MMSET3).mean(),
                    }
                )
    save(pd.DataFrame(result), "fresh_inference.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    replay(a.cache, a.write)
