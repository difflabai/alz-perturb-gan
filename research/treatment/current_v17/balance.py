"""Can the frozen ALZ recipe reproduce a known displacement without inventing one?"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

from v17 import (
    DIM,
    HERE,
    SEEDS,
    STEPS,
    Space,
    batches,
    build,
    configuration,
    paired,
)


def synthetic(positive):
    n = 256
    z = np.random.default_rng(1235).normal(size=(n, DIM))
    delta = positive * np.array([1.6, -1.2] + [0.0] * (DIM - 2))
    coord = np.vstack([z - delta / 2, z + delta / 2]).astype(np.float32)
    s = Space(
        "shift" if positive else "null",
        coord,
        np.repeat([0, 1], n),
        np.tile(np.arange(n), 2),
        np.arange(n // 2),
        np.arange(n // 2, n),
        np.arange(DIM),
        np.eye(DIM),
    )
    s.validate()
    return s


def balanced_batches(space, seed):
    perm = np.random.default_rng([seed, 371])
    stream = batches(space, seed)
    while True:
        pairs = dict((next(stream), next(stream)))
        assert set(pairs) == {0, 1}
        for chunk in [slice(0, 32), slice(32, 64)]:
            ids = np.r_[pairs[0][chunk], pairs[1][chunk]][perm.permutation(64)]
            labels = torch.tensor(space.labels[ids], dtype=torch.long)
            yield labels, ids


def collisions(seed):
    # A draw carries a class. A support point can have several draws in one
    # batch. The v17 prior update also evaluates unique points only, so it
    # cannot recover a single class per point from these mixed labels.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        tr, _, _ = build(seed)
        labels, _ = next(balanced_batches(synthetic(1), seed))
        result = []
        for phase in ["critic", "generator"]:
            _, ids = tr._sample_training_prior(64)
            a, b = [set(ids[labels == k].tolist()) for k in (0, 1)]
            result.append((phase, len(a | b), len(a & b)))
    return result


def separate_batches(space, seed, k):
    draw = np.random.default_rng([seed, 4187])
    use = [
        np.flatnonzero((space.labels == k) & (space.donor == d))
        for d in np.sort(space.train)
    ]
    rows = [r for r in use if len(r)]
    count = np.array([len(r) for r in rows])
    offsets = np.cumsum(count) - count
    indices = np.concatenate(rows)
    while True:
        choose = draw.integers(len(rows), size=64)
        yield k, indices[offsets[choose] + draw.integers(count[choose])]


def one_model(space, seed, mode, steps, arm=None, *, challenger=False):
    assert mode in ("alternating", "separate")
    assert (mode == "separate") == (arm in (0, 1))
    out = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        trainer, g, d = build(seed, challenger=challenger)
        if mode == "alternating":
            stream = batches(space, seed)
        else:
            stream = separate_batches(space, seed, arm)
        for step in range(1, max(steps) + 1):
            k, idx = next(stream)
            g.select(k)
            d.select(k)
            trainer.step(torch.from_numpy(space.coord[idx]))
            if step in steps:
                with torch.no_grad():
                    if arm is None:
                        projected = paired(g, trainer.prior.base.z)
                        assert projected.shape == (2, 64, DIM)
                    else:
                        projected = g(trainer.prior.base.z).numpy().copy()
                        assert projected.shape == (64, DIM)
                    assert np.isfinite(projected).all()
                    out[f"support_{step}"] = projected
        assert trainer.completed_steps == max(steps)
        for key, t in g.net.state_dict().items():
            out["net." + key] = t.detach().cpu().numpy().copy()
        out["centers"] = trainer.prior.base.z.detach().cpu().numpy().copy()
    return out


def fit(space, seed, mode, steps=STEPS, *, model=None):
    model = one_model if model is None else model
    if mode != "separate":
        return model(space, seed, mode, steps)
    assert not any(n % 2 for n in steps)
    half = [n // 2 for n in steps]
    arms = [model(space, seed, mode, half, k) for k in (0, 1)]
    out = {
        f"arm{k}." + key: a
        for k, r in enumerate(arms)
        for key, a in r.items()
        if not key.startswith("support_")
    }
    for n in steps:
        out[f"support_{n}"] = np.stack([r[f"support_{n // 2}"] for r in arms])
    return out


def assess(pred, held):
    x, y = pred.astype(float), held.astype(float)
    a = x[1].mean(0) - x[0].mean(0)
    b = y[1].mean(0) - y[0].mean(0)
    size = np.linalg.norm(a)
    true = np.linalg.norm(b)
    return {
        "size": size,
        "expected": true,
        "cosine": (a @ b) / (size * true) if min(size, true) > 1e-9 else np.nan,
        "error": np.linalg.norm(a - b),
        "energy": np.mean(
            [
                cdist(p, q).mean() - 0.5 * cdist(p, p).mean()
                for p, q in zip(x, y, strict=True)
            ]
        ),
    }


def case(space, seed, mode, steps):
    idx = np.isin(space.donor, space.train)
    held = np.stack([space.coord[(space.labels == k) & ~idx] for k in (0, 1)])
    x = np.stack([space.coord[(space.labels == k) & idx] for k in (0, 1)])
    rows = []
    if mode in ["pooled", "empirical"]:
        a = x if mode == "empirical" else np.stack([np.vstack(x)] * 2)
        s = {0: a}
    else:
        result = fit(space, seed, mode, steps)
        s = {n: result[f"support_{n}"] for n in steps}
    for n, y in s.items():
        rows.append(
            {
                "test": space.name,
                "mode": mode,
                "seed": seed,
                "updates": n,
                **assess(y, held),
            }
        )
    return pd.DataFrame(rows)


def run(seed, write, quick=False):
    torch.set_num_threads(1)
    configuration()
    print("Mixed batches, unique supports and conflicts", collisions(seed), flush=True)
    frames = []
    start = time.monotonic()
    for positive in [1, 0]:
        space = synthetic(positive)
        for mode in ["pooled", "empirical", "alternating", "separate"]:
            d = case(space, seed, mode, [10, 50] if quick else STEPS)
            frames.append(d)
            print(
                round(time.monotonic() - start, 2),
                d.round(4).iloc[-1].to_dict(),
                flush=True,
            )
    if quick:
        return
    out = pd.concat(frames, ignore_index=True)
    path = HERE / f"balance_{seed}.csv"
    if write:
        out.to_csv(path, index=False, float_format="%.10g")
    else:
        pd.testing.assert_frame_equal(
            out,
            pd.read_csv(path, keep_default_na=False, na_values=[""]),
            check_dtype=False,
            rtol=1e-6,
            atol=1e-7,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--write", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    run(args.seed, args.write, args.quick)
