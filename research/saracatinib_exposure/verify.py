"""Restore model weights, check conditional inference, and verify every bound witness."""

import json
import os

import numpy as np
import pandas as pd
import torch
from fit import FOLDS, SPEC_FILE, data
from forecast import THRESHOLDS
from source import HERE
from train import (
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    seeded_cpu_rng,
)


def check_models(residual):
    spec = json.loads(SPEC_FILE.read_bytes())
    prefix = "residual_" if residual else ""
    forecasts = pd.read_csv(
        HERE / (prefix + "forecasts.csv"), dtype={"fold": str, "point": str}
    )
    results = []
    cpus = os.sched_getaffinity(0)
    for fold in FOLDS:
        _, raw, meta = data(fold, residual)
        for variant in spec["variants"]:
            for seed in spec["seeds"]:
                path = HERE / (prefix + "weights") / f"{fold}-{variant}-{seed}.npz"
                with np.load(path) as a, seeded_cpu_rng(seed):
                    cfg = spec["variants"][variant].copy()
                    lr = cfg.pop("lr")
                    model = ConditionalPGAN(
                        2,
                        1,
                        seed,
                        recipe_name=spec["recipe"],
                        learning_rate=lr,
                        settings=TrainingSettings(**spec["settings"], **cfg),
                    )
                    os.sched_setaffinity(0, cpus)
                    for name, module in [
                        ("generator", model.G),
                        ("critic", model.D),
                        ("prior", model.prior),
                    ]:
                        state = {}
                        for key in module.state_dict():
                            v = a[f"{name}.{key}"]
                            state[key] = (
                                json.loads(v.item())
                                if key.endswith("_extra_state")
                                else torch.from_numpy(v)
                            )
                        module.load_state_dict(state)
                    (noise,) = (
                        x
                        for x in model.prior.modules()
                        if isinstance(x, NormalNoiseManipulator)
                    )
                    noise.sigma = spec["draw_jitter"]
                    new = model.sample(0, 4096, seed=8003 + seed).astype(np.float32)
                    np.testing.assert_array_equal(new, a["draws_3000"])
                    real = new.astype(float) * a["sd"] + a["mean"]
                    out = forecasts[
                        (forecasts.fold == fold)
                        & (forecasts.method == f"{variant}_{seed}_3000")
                    ]
                    for row in out.itertuples():
                        dist = np.abs(real[:, 0] - row.plasma)
                        ordered = np.argsort(dist, kind="stable")
                        edge = dist[ordered[127]]
                        interior = dist < edge
                        boundary = dist == edge
                        y = np.maximum(
                            real[:, 1] + float(meta.get("slope", 0)) * row.plasma, 0.0
                        )
                        z = np.column_stack([y, *[y >= t for t in THRESHOLDS]])
                        avg = (
                            z[interior].sum(0)
                            + (128 - interior.sum()) * z[boundary].mean(0)
                        ) / 128
                        np.testing.assert_allclose(
                            avg,
                            [row.predicted_csf, row.p_ge_2, row.p_ge_5, row.p_ge_10],
                            rtol=1e-8,
                            atol=1e-9,
                        )
                    results.append(
                        {
                            "target": "residual" if residual else "raw",
                            "fold": fold,
                            "variant": variant,
                            "seed": seed,
                            "observed_plasma_min": raw[:, 0].min(),
                            "observed_plasma_max": raw[:, 0].max(),
                            "generated_plasma_min": real[:, 0].min(),
                            "generated_plasma_max": real[:, 0].max(),
                        }
                    )
    return results


def check_bounds():
    bounds = pd.read_csv(HERE / "exposure_bounds.csv")
    examples = pd.read_csv(HERE / "feasibility_examples.csv")
    for row in bounds.itertuples():
        rows = examples[
            (examples["mode"] == row.mode) & (examples.threshold == row.threshold)
        ]
        assert set(rows.above) == set(range(row.min_count, row.max_count + 1))
        for example in rows.itertuples():
            x = np.array(json.loads(example.values))
            assert (
                len(x) == 13
                and (x >= 0).all()
                and (x >= row.threshold).sum() == example.above
            )
            tol = 0.0500001 if row.mode != "as_printed" else 1e-8
            assert abs(x.mean() - 4.3) < tol and abs(x.std(ddof=1) - 2.5) < tol
            if row.mode == "both_reported_units":
                assert (
                    abs(x.mean() * 0.542 - 2.3) < 0.05
                    and abs(x.std(ddof=1) * 0.542 - 1.3) < 0.05
                )

    # Extremal sample medians occur with seven equal values on one side and
    # the other six equal on the other side, minimizing variance for a gap.
    for mean, sign in [(4.25, -1), (4.35, 1)]:
        median = mean + sign * 2.55 * np.sqrt(12 * 6 / (13 * 7))
        other = (13 * mean - 7 * median) / 6
        extremum = np.r_[np.full(7, median), np.full(6, other)]
        np.testing.assert_allclose(
            [extremum.mean(), np.median(extremum), extremum.std(ddof=1)],
            [mean, median, 2.55],
        )

    # Two values at 10 require this minimum sample SD, even with all 11 lows equal.
    def required(m):
        return (10 - m) * np.sqrt(2 * 13 / (11 * 12))

    assert required(4.3) > 2.5 and required(4.349) < 2.55
    assert required(2.35 / 0.542) > 1.35 / 0.542


if __name__ == "__main__":
    import argparse

    from source import save

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    results = check_models(False) + check_models(True)
    save(pd.DataFrame(results), "generated_support.csv", args.write)
    check_bounds()
    print(
        "Reproduced checkpoint inference for all 32 final models and checked every threshold-count witness."
    )
