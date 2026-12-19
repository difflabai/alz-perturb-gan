"""Keep Unified v21 predictions separate and lock all outputs before scoring held donors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from control_v21 import FILE, allowed, challenge, read
from refit_inputs import restore
from v17 import HERE, SEEDS, STEPS, VERSION, WHEEL_SHA256, Conditional, paired

OUT = HERE / "v21"
FOLDS = tuple("fold" + str(i) for i in range(3))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_state(state, mode, signature, seed):
    if (
        state["training_sha256"].item() != signature
        or state["seed"].item() != seed
        or state["recipe"].item() != "unified_v21"
        or state["release"].item() != VERSION
        or state["mode"].item() != mode
        or state["wheel_sha256"].item() != WHEEL_SHA256
    ):
        raise ValueError("Changed fit metadata")
    if not np.array_equal(state["steps"], STEPS):
        raise ValueError("Step mismatch")
    for n in STEPS:
        v = state[f"support_{n}"]
        if v.shape != (2, 64, 8) or not np.isfinite(v).all():
            raise ValueError("Invalid support")

    def restore_net(prefix, k):
        model = Conditional(16, 8)
        model.net.load_state_dict(
            {
                name: torch.from_numpy(state[prefix + "net." + name])
                for name in model.net.state_dict()
            }
        )
        centers = torch.from_numpy(state[prefix + "centers"])
        if k is None:
            return paired(model, centers)
        model.select(k)
        return model(centers).detach().numpy()

    if mode == "alternating":
        result = restore_net("", None)
    else:
        result = np.stack([restore_net(f"arm{k}.", k) for k in (0, 1)])
    if not np.array_equal(result, state[f"support_{STEPS[-1]}"]):
        raise ValueError("Prediction replay failed")


def active():
    result = allowed(read(FILE))
    if not result:
        raise ValueError("No recipe passed both controls")
    return result


def reference(fold, seed):
    signatures = set()
    for group in ("fit", "independent"):
        with np.load(HERE / group / f"{fold}-{seed}.npz", allow_pickle=False) as old:
            if old["seed"].item() != seed:
                raise ValueError("Mismatched baseline")
            signatures.add(old["training_sha256"].item())
    if len(signatures) != 1:
        raise ValueError("Inconsistent training splits")
    return signatures.pop()


def train_one(cache, mode, fold, seed, check):
    if mode not in active() or fold not in FOLDS or seed not in SEEDS:
        raise ValueError("Ineligible method, fold or seed")
    path = OUT / f"{mode}-{fold}-{seed}.npz"
    expected = reference(fold, seed)
    with np.load(
        cache / "current_v17" / "splits" / f"{fold}.npz", allow_pickle=False
    ) as raw:
        sp = restore(raw)
    sp.validate()
    if sp.name != fold or sp.signature() != expected:
        raise ValueError("Changed input projection")
    state = challenge(sp, seed, mode)
    state.update(
        training_sha256=np.array(expected),
        seed=np.array(seed),
        recipe=np.array("unified_v21"),
        release=np.array(VERSION),
        wheel_sha256=np.array(WHEEL_SHA256),
        mode=np.array(mode),
        steps=np.array(STEPS),
    )
    check_state(state, mode, expected, seed)
    if check or path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(state) != set(old.files) or any(
                v.dtype != old[k].dtype
                or v.shape != old[k].shape
                or v.tobytes() != old[k].tobytes()
                for k, v in state.items()
            ):
                raise ValueError(f"Refit changed {path.name}")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **state)
        temp.replace(path)
    print(mode, fold, seed, digest(path), flush=True)


def lock(check=True):
    torch.set_num_threads(1)
    record = {
        "design": digest(HERE / "UPGRADE_PLAN.md"),
        "controls": digest(FILE),
        "files": {},
    }
    for mode in active():
        for fold in FOLDS:
            for seed in SEEDS:
                path = OUT / f"{mode}-{fold}-{seed}.npz"
                with np.load(path, allow_pickle=False) as state:
                    check_state(state, mode, reference(fold, seed), seed)
                record["files"][path.name] = digest(path)
    if set(record["files"]) != {p.name for p in OUT.glob("*.npz")}:
        raise ValueError("Unexpected states")
    path = OUT / "lock.json"
    if check:
        if json.loads(path.read_text()) != record:
            raise ValueError("Changed predictions")
    else:
        path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print(len(record["files"]), "final predictions replayed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--lock", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.cache is not None:
        if a.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private directory outside the checkout")
        for mode in active():
            for seed in SEEDS:
                if a.seed and seed != a.seed:
                    continue
                for fold in FOLDS:
                    train_one(a.cache, mode, fold, seed, a.check)
    elif not a.lock:
        p.error("Specify --cache for fitting or --lock for replay")
    if a.lock:
        lock(a.check)


if __name__ == "__main__":
    main()
