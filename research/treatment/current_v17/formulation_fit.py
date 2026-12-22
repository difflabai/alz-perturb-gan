"""Profile the same tissues on the ALZ Unified v17 formulation, with an unchanged v21 control."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import active_receipts
    import active_tissues as v
    import context_data as c
    import label_lock
require_local(v, c, v.active, v.label_fit, label_lock, active_receipts)
D, HERE, SEEDS, STEPS, lf, active = c.D, c.HERE, c.SEEDS, c.STEPS, v.label_fit, v.active
P = HERE / "formulation_check"
PLAN = HERE / "FORMULATION_CHECK_PLAN.md"
ARMS = ("v17-mixed", "v21-mixed")
NEW, OLD = ARMS
TISSUE = {"copd": "lung", "alz": "brain", "osteo": "formation"}[D]
N = 5 if D == "osteo" else 3


def setup(wheel):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = active.configuration()
    if wheel:
        active.audit(wheel)
    if (
        cfg["recipe"] != "unified_v17"
        or v.ARMS[NEW] != ("unified_v17", "mixed")
        or v.ARM != OLD
        or tuple(SEEDS) != (22, 251)
        or tuple(STEPS) != (750, 1500, 3000)
    ):
        raise ValueError("Recipe mismatch")
    active_receipts.run(True, None)


def tissue_models(cache, seed):
    # Every generator uses the original training partition. Bind the current library configuration explicitly.
    with patch.object(lf, "configuration", active.configuration):
        yield from v.tissues(cache, seed)


def fit(space, seed, meta, steps):
    with patch.object(lf, "configuration", active.configuration):
        if D == "alz":
            with local_imports():
                import shared_fit as brain
            require_local(brain, brain.af)
            if meta is None or brain.af.ARM != OLD:
                raise ValueError("Age-matched source required")
            with patch.object(
                lf, "training", lambda *args: brain.af.batches(meta, *args)
            ):
                return lf.fit(space, seed, *v.ARMS[NEW], steps=steps)
        if meta is not None:
            raise ValueError("Unexpected strata")
        return lf.fit(space, seed, *v.ARMS[NEW], steps=steps)


def read_archive(path, space, arm, seed):
    with np.load(path, allow_pickle=False) as f:
        if (
            f["seed"].item() != seed
            or f["arm"].item() != arm
            or f["training_sha256"].item() != space.signature()
            or f["release"].item() != active.TRAINED
            or f["wheel_sha256"].item() != active.TRAINED_WHEEL
            or f["status"].item() != "completed"
        ):
            raise ValueError("Wrong benchmark")
        return {k: f[k] for k in f.files}


def records(space, seed, reference, meta):
    current = read_archive(reference, space, OLD, seed)
    if D == "alz":
        with local_imports():
            import shared_fit as brain
        if (
            current["sample_sha256"].item()
            != brain.af.sample_id(brain.af.strata(space, meta))
            or current["resolution"].item() != brain.OLDER
        ):
            raise ValueError("Age group changed")
    record = {
        "disease": D,
        "tissue": TISSUE,
        "seed": seed,
        "fold": space.name,
        "signature": space.signature(),
        "baseline": c.stamp(reference),
        "recipe": v.ARMS[NEW][0],
        "release": active.RELEASE,
        "wheel": active.WHEEL_SHA256,
        "source": c.stamp(Path(__file__)),
        "plan": c.stamp(PLAN),
    }
    return record, current


def file(root, fold, seed):
    return root / f"{TISSUE}-{fold}-{seed}.npz"


def read_state(root, space, seed, path, meta):
    record, baseline = records(space, seed, path, meta)
    p = file(root, space.name, seed)
    with np.load(p, allow_pickle=False) as state:
        info = json.loads(state["receipt"].item())
        if info != record:
            raise ValueError("Mismatched fit")
        data = {k: state[k] for k in state.files if k != "receipt"}
    if D == "copd" and data["status"].item() == "completed":
        with local_imports():
            import lung_fit
        require_local(lung_fit)
        archived = read_archive(lung_fit.path(NEW, space.name, seed), space, NEW, seed)
        v.benchmark.compare(data, archived)
    return data, baseline


def train(root, cache, seed, smoke=False, check=False):
    if root.resolve().is_relative_to(HERE.parents[2]) and not check:
        raise ValueError("Use an external folder for training")
    if not check:
        root.mkdir(exist_ok=True, parents=True)
    trials = []
    for sp, path, meta in tissue_models(cache, seed):
        if set(sp.train) & set(sp.test):
            raise ValueError("Donor leakage")
        record, _ = records(sp, seed, path, meta)
        out = file(root, sp.name, seed)
        if smoke:
            state = fit(sp, seed, meta, (2,))
            if state["status"].item() != "completed" or state["support_2"].shape != (
                2,
                64,
                8,
            ):
                raise ValueError("Probe failed")
        else:
            if check or not out.exists():
                state = fit(sp, seed, meta, STEPS)
            if not check and not out.exists():
                with out.with_suffix(".tmp").open("xb") as stream:
                    np.savez_compressed(
                        stream, receipt=json.dumps(record, sort_keys=True), **state
                    )
                out.with_suffix(".tmp").replace(out)
            previous, _ = read_state(root, sp, seed, path, meta)
            if check:
                if set(previous) != set(state):
                    raise ValueError("Incomplete replay")
                for k, val in previous.items():
                    np.testing.assert_array_equal(val, state[k])
            state = previous
        print(
            D,
            TISSUE,
            sp.name,
            seed,
            state["status"].item(),
            int(state.get("failed_at", -1)),
            flush=True,
        )
        trials.append(sp.name)
    if len(trials) != N or len(set(trials)) != N:
        raise ValueError("Fold count")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = cli.parse_args()
    setup(args.wheel)
    train(args.root, args.cache, args.seed, args.smoke, args.check)
