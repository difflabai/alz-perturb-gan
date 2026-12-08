"""Forecast a slower approach to 23 mg from the schedule effect at 10 mg."""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import inputs, save, training
from fit import SPEC_FILE, archive, restore, seeded_cpu_rng


def fraction(n, k):
    return (k + 0.5) / (n + 1)


def odds_ratio(fast, slow):
    return slow / (1 - slow) * (1 - fast) / fast


def shifted(anchor, odds):
    return anchor * odds / (1 - anchor + anchor * odds)


def issue(event, method, anchor, odds):
    slow = shifted(anchor, odds)
    return {
        "event": event,
        "method": method,
        "odds_ratio": odds,
        "direct": anchor,
        "intermediate": slow,
        "slow_minus_direct": slow - anchor,
    }


def predict(cache, write):
    torch.set_num_threads(1)
    cpus = os.sched_getaffinity(0)
    spec = json.loads(SPEC_FILE.read_bytes())
    results, diagnostics, bounds = [], [], []
    for _, row in training(cache).iterrows():
        raw, meta = inputs(row)
        event = row.event
        anchor = row.direct_cases / row.direct_n
        real = np.array(
            [fraction(row[a + "_n"], row[a + "_cases"]) for a in ("fast", "slow")]
        )
        results.extend(
            [
                issue(event, "no_schedule_effect", anchor, 1.0),
                issue(event, "empirical", anchor, odds_ratio(*real)),
            ]
        )
        compatible_predictions = []
        for fk, sk in itertools.product(
            range(row.fast_low, row.fast_high + 1),
            range(row.slow_low, row.slow_high + 1),
        ):
            ratio = odds_ratio(fraction(row.fast_n, fk), fraction(row.slow_n, sk))
            compatible_predictions.append(shifted(anchor, ratio))
        bounds.append(
            {
                "event": event,
                "count_combinations": len(compatible_predictions),
                "intermediate_low": min(compatible_predictions),
                "intermediate_high": max(compatible_predictions),
            }
        )
        for variant in spec["variants"]:
            ensemble = {}
            for seed in spec["seeds"]:
                with np.load(archive(event, variant, seed)) as a:
                    for k, v in meta.items():
                        np.testing.assert_array_equal(a[k], v)
                    mean, sd = raw.mean(axis=0), raw.std(axis=0)
                    np.testing.assert_array_equal(a["mean"], mean)
                    np.testing.assert_array_equal(a["sd"], sd)
                    with seeded_cpu_rng(seed):
                        model = restore(a, spec, variant, seed, cpus)
                        original, fresh = (
                            model.sample(0, 4096, seed=i + seed).astype(np.float32)
                            for i in (8003, 9003)
                        )
                    np.testing.assert_array_equal(original, a["draws_3000"])
                    assert not np.array_equal(original, fresh)
                    for step, draw in [
                        (750, a["draws_750"]),
                        (1500, a["draws_1500"]),
                        (3000, original),
                        ("fresh", fresh),
                    ]:
                        binary = draw.astype(float) * sd + mean >= 0.5
                        rates = []
                        for code in (0, 1):
                            selected = binary[:, 0] == code
                            n, k = int(selected.sum()), int(binary[selected, 1].sum())
                            synthetic = fraction(n, k) if n else real[code]
                            rates.append((real[code] + synthetic) / 2)
                            diagnostics.append(
                                {
                                    "event": event,
                                    "variant": variant,
                                    "seed": seed,
                                    "step": step,
                                    "slow": code,
                                    "synthetic_n": n,
                                    "synthetic_cases": k,
                                    "used_empirical_fallback": int(n == 0),
                                }
                            )
                        ensemble.setdefault(step, []).append(rates)
            for step, est in ensemble.items():
                results.append(
                    issue(
                        event,
                        f"{variant}_{step}",
                        anchor,
                        odds_ratio(*np.mean(est, axis=0)),
                    )
                )
    save(pd.DataFrame(results), "forecasts", write)
    save(pd.DataFrame(diagnostics), "draws", write)
    save(pd.DataFrame(bounds), "rounding", write)
    save(
        pd.DataFrame(
            {
                "reference": ["no_increment", "all", "source_MMSE_0_to_16"],
                "sib_difference": [0, 2.2, 3.1],
            }
        ),
        "cognitive_forecasts",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    predict(args.cache, args.write)
