"""Generate weights in the real ALZ v17 ParticleGAN search, using development data only."""

import argparse
import sys

import numpy as np
import pandas as pd

from catalog import FEATURES, ROOT, SEEDS, STUDY, save
from inputs import features, weights

sys.path.insert(0, str(ROOT / "repurpose"))
from search import KEEP, propose, spec


def screen(data, w, keep):
    x, y, m = data
    pred = np.sign(x @ w.T)
    agree = 0.5 + 0.5 * (m * y) @ pred / m.sum()
    order = np.argsort(-agree, kind="stable")
    info = {
        "trials": len(w),
        "unique": len(np.unique(w, axis=0)),
        "sd": float(w.std(0).mean()),
        "distinct_orders": len(np.unique(pred.T, axis=0)),
        "best": float(agree[order[0]]),
        "retained": keep,
    }
    return order[:keep], info


def fit(seed, check=False):
    config = spec()
    if config["release"] != "0.18.1" or config["recipe"] != "unified_v17" or KEEP != 24:
        raise ValueError("Unexpected ParticleGAN setup")
    a, x, y = features()
    data = []
    for folds in ([0, 1, 2], [3], [4]):
        t = a[a.fold.isin(folds)]
        assert np.isfinite(y[t.index]).all() and t.dose.eq(10).all()
        data.append((x[t.index], y[t.index], weights(t)))
    log = []
    draws = []

    def select(name, w, stage, keep):
        ix, info = screen(data[stage], w, keep)
        log.append(dict(seed=seed, method=name, stage=stage + 1, **info))
        frame = pd.DataFrame(w, columns=FEATURES)
        frame.insert(0, "selected", np.isin(frame.index, ix))
        frame.insert(0, "stage", stage + 1)
        frame.insert(0, "method", name)
        draws.append(frame)
        return ix

    initial = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    top = select("Initial", initial, 0, KEEP)
    examples = initial[top]
    mean = examples.mean(0)
    gauss = mean + np.random.default_rng(seed + 13).standard_normal((KEEP, KEEP)) @ (
        examples - mean
    ) / np.sqrt(KEEP - 1)
    methods = {
        "Examples": examples,
        "Gaussian": gauss.clip(-1, 1),
        "Random": np.random.default_rng(seed + 14).uniform(-1, 1, examples.shape),
    }
    attempts = []
    for name, idx in (
        ("ranked", top),
        ("reversed", top[::-1]),
        ("draw order", np.sort(top)),
    ):
        try:
            candidates = list(propose(initial[idx].copy(), seed))
        except RuntimeError as exc:
            if "Numerical failure at step" not in str(exc):
                raise
            attempts.append({"order": name, "error": str(exc)})
            print(STUDY, seed, name, exc, flush=True)
            continue
        if [s for s, _ in candidates] != [300, 750, 1200]:
            raise ValueError("Missing step")
        attempts.append({"order": name, "error": None})
        methods.update({f"ParticleGAN {s}": w for s, w in candidates})
        break
    else:
        save(f"attempts_{seed}.json", attempts, check)
        raise ValueError("No successful run")
    chosen = {"Mean example": mean}
    for name, w in methods.items():
        w = w[select(name, w, 1, 4)]
        chosen[name] = w[select(name, w, 2, 1)[0]]
    save(f"attempts_{seed}.json", attempts, check)
    save(f"history_{seed}.csv", pd.DataFrame(log), check)
    save(f"proposals_{seed}.csv.gz", pd.concat(draws, ignore_index=True), check)
    save(
        f"selected_{seed}.csv",
        pd.DataFrame(chosen, index=FEATURES).T.rename_axis("method").reset_index(),
        check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    fit(args.seed, args.check)
