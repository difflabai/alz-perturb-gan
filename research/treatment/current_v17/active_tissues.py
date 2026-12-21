"""Refit the tissue generators used in CellGemma prompts and verify stored profiles."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import active_release as active
import active_train as benchmark
import context_data as context
import label_fit
from context_data import ARM, SEEDS, D, stamp
from label_control import ARMS


def tissues(cache, seed):
    if ARM != "v21-mixed" or ARM not in benchmark.saved.active() or seed not in SEEDS:
        raise ValueError("Unexpected arm or seed")
    if D == "copd":
        import lung_fit as lung

        if ARM not in lung.lock():
            raise ValueError("Incomplete whole-lung comparison")
        for fold in lung.ld.FOLDS:
            space, _, _ = lung.ld.training(cache, fold)
            yield space, lung.path(ARM, fold, seed), None
    elif D == "alz":
        import shared_fit as brain

        with patch.object(label_fit, "configuration", active.configuration):
            if brain.OLDER not in brain.lock() or brain.af.ARM != ARM:
                raise ValueError("Different shared study")
        for fold in brain.FOLDS:
            space, _, meta = brain.sd.verify(cache, fold)
            yield space, brain.path(brain.OLDER, fold, seed), meta
    elif D == "osteo":
        import formation_profiles as bone

        bone.frozen()
        x, _, g = bone.f.data(cache)
        for job in bone.f.jobs():
            if job[0].endswith("-16"):
                space, _, _ = bone.f.space(x, g, job)
                yield space, bone.f.path(space.name, seed), None
    else:
        raise ValueError("Unexpected disease")


def refit(cache, seed):
    results = []
    for space, path, meta in tissues(cache, seed):
        with patch.object(label_fit, "configuration", active.configuration):
            if D == "alz":
                import shared_fit as brain

                if meta is None:
                    raise ValueError("Missing strata")
                state = brain.component(space, meta, seed, brain.OLDER)
            else:
                state = label_fit.fit(space, seed, *ARMS[ARM])
        with np.load(path, allow_pickle=False) as old:
            if (
                old["training_sha256"].item() != space.signature()
                or old["seed"].item() != seed
                or old["arm"].item() != ARM
                or old["release"].item() != active.TRAINED
                or old["wheel_sha256"].item() != active.TRAINED_WHEEL
            ):
                raise ValueError("Different model")
            extra = {"sample_sha256", "resolution"} if D == "alz" else set()
            if extra and (
                old["sample_sha256"].item()
                != brain.af.sample_id(brain.af.strata(space, meta))
                or old["resolution"].item() != brain.OLDER
            ):
                raise ValueError("Changed age and sex strata")
            n = benchmark.compare(
                state, {k: old[k] for k in old.files if k not in extra}
            )
        row = {
            "arm": ARM,
            "seed": seed,
            "fold": space.name,
            "release": active.RELEASE,
            "wheel": active.WHEEL_SHA256,
            "reference": active.TRAINED,
            "checkpoint": stamp(path),
            "fields": n,
        }
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    if len(results) != (5 if D == "osteo" else 3):
        raise ValueError("Incomplete tissue panel")
    return results


def verify(source, cache):
    with (
        patch.object(context, "configuration", active.configuration),
        patch.object(label_fit, "configuration", active.configuration),
    ):
        context.run(source, cache, check=True)
    if D == "osteo":
        import formation_profiles as bone

        history, g = bone.frozen()
        x, _, genes = bone.f.data(cache)
        np.testing.assert_array_equal(g, genes)
        for job in bone.f.jobs():
            if job[0].endswith("-16"):
                for key, a in bone.histories(job, x, g).items():
                    np.testing.assert_array_equal(history[job[0]][key], a)
        print("Bone formation projections checked")
    print("Rebuilt the archived tissue inputs on ParticleGAN", active.RELEASE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int, choices=SEEDS)
    group.add_argument("--profiles", type=Path)
    a = cli.parse_args()
    active.configuration()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.seed:
        refit(a.cache, a.seed)
    else:
        verify(a.profiles, a.cache)
