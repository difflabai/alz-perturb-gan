"""Why can two published v17 variants produce the same draws?

Use only generated Gaussian input for the route probe. The separate comparison
of matched private checkpoint *values* emits counts only.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit import (
    ConditionalPGAN,
    TrainingSettings,
    config,
    seeded_cpu_rng,
    setup,
    validate_rates,
)
from freeze import table
from participants import HERE, cache, digest


def probe(width, variant, steps=6):
    settings = config()
    params = settings["variants"][variant].copy()
    lr = params.pop("lr")
    seed = 22
    calls = Counter()

    def count(frame, event, arg):
        if event != "call":
            return
        name = frame.f_code.co_name
        if name not in {
            "unified_v17_pullback_step",
            "g_loss",
            "d_loss",
            "critic_slack_loss",
        }:
            return
        path = Path(frame.f_code.co_filename)
        if path.parent.name == "_unified_v17":
            calls[name] += 1

    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            width,
            1,
            seed,
            recipe_name=settings["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**settings["settings"], **params),
        )
        validate_rates(model)
        loss = model.trainer.loss
        assert loss.t1c.eps == params["rhbi_eps"] and loss.t1c.rho == params["rhbi_rho"]
        data = np.random.default_rng(8).normal(size=(40, width))
        before = sys.getprofile()
        try:
            sys.setprofile(count)
            model.fit(data, np.zeros(40, int), steps, min_condition_rows=2)
        finally:
            sys.setprofile(before)
        return {
            "width": width,
            "variant": variant,
            "steps": steps,
            "eps": loss.t1c.eps,
            "rho": loss.t1c.rho,
            "critic_weight": loss.critic_weight,
            "adversarial": model.trainer.recipe.loss,
            "pullback": calls["unified_v17_pullback_step"],
            "g_loss": calls["g_loss"],
            "d_loss": calls["d_loss"],
            "critic_slack": calls["critic_slack_loss"],
            "draw": digest(model.sample(0, 64, seed)),
        }


def compare():
    checks = pd.read_csv(HERE / "fit_checks.csv")
    out = []
    for name, rows in checks.query("size=='full'").groupby("study"):
        counts = Counter()
        for (fold, seed, step), block in rows.groupby(["fold", "seed", "step"]):
            files = [
                cache() / f"{name}-{fold}-full-{v}-{seed}" / f"{step}.npz"
                for v in ("primary", "challenger")
            ]
            assert (
                len(block) == 2
                and block.variant.nunique() == 2
                and block.training_hash.nunique() == 1
            )
            with (
                np.load(files[0], allow_pickle=False) as a,
                np.load(files[1], allow_pickle=False) as b,
            ):
                assert (
                    set(a.files) == set(b.files)
                    and a["signature"].item() != b["signature"].item()
                )
                for part in ["G", "D", "prior"]:
                    keys = [k for k in a.files if k.startswith(part + ".")]
                    assert keys
                    counts[part] += int(all(np.array_equal(a[k], b[k]) for k in keys))
            counts["matched"] += 1
            counts["draws"] += int(block.draw_hash.nunique() == 1)
            counts["probabilities"] += int(block.forecast_hash.nunique() == 1)
        out.append(dict(study=name, **counts))
    result = pd.DataFrame(out)
    if result.matched.sum() != 54:
        raise ValueError("Unexpected checkpoint count")
    return result


def run(write, synthetic):
    setup()
    torch.set_num_threads(1)
    frame = pd.DataFrame(
        [probe(width, v) for width in [4, 7, 8, 17] for v in config()["variants"]]
    )
    frame["same_draw"] = frame.groupby("width").draw.transform("nunique") == 1
    table("routes", frame, write)
    print(frame.drop(columns="draw").to_string(index=False))
    if not synthetic:
        result = compare()
        table("matched", result, write)
        print(result.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    run(args.write, args.synthetic)
